import hashlib
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "training/tools/prepare_lora_style_subset.py"
spec = importlib.util.spec_from_file_location("prepare_lora_style_subset", SCRIPT)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class StyleSubsetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.paths = []
        for index in range(9):
            path = self.images / f"{index:02d}.png"
            Image.new("RGB", (96, 64), (index * 25, 40, 80)).save(path)
            self.paths.append(path)
        self.meta = self.make_meta("input", self.paths)

    def make_meta(self, name, paths, extra_records=None):
        entries = {}
        for language in ("en", "zh"):
            rows = [
                {
                    "image": str(path),
                    "width": 96,
                    "height": 64,
                    "conversations": [
                        {"from": "human", "value": f"{language} caption of {path.stem}"},
                        {"from": "gpt", "value": "<image>"},
                    ],
                }
                for path in paths
            ]
            if language == "zh":
                rows.reverse()  # Language files intentionally have different orders.
            rows.extend(extra_records or [])
            annotation = self.root / f"{name}_{language}.jsonl"
            dataset.write_jsonl(annotation, rows)
            entries[f"{name}_{language}"] = {
                "root": "/",
                "annotation": str(annotation),
                "length": len(rows),
                "language": language,
            }
        meta = self.root / f"{name}.json"
        dataset.write_json(meta, entries)
        return meta

    def build(self, name="output", extra=()):
        output = self.root / name
        args = dataset.parse_args(
            [
                "--input-meta",
                str(self.meta),
                "--output-dir",
                str(output),
                "--dataset-name",
                "test_style",
                "--train-count",
                "4",
                "--validation-count",
                "2",
                "--seed",
                "17",
                "--contact-sheet-count",
                "4",
                *extra,
            ]
        )
        report = dataset.build_dataset(args)
        rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
        return output, report, rows

    def test_exact_unique_counts_bilingual_grouping_and_original_resolution(self):
        original = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.paths}
        output, report, rows = self.build()
        self.assertEqual(report["split_counts"], {"train": 4, "val": 2})
        self.assertEqual(report["annotation_counts"], {"train": 8, "val": 4})
        self.assertEqual(report["candidate_images_decoded"], 6)
        self.assertEqual(output.stat().st_mode & 0o777, 0o755)
        for row in rows:
            self.assertEqual({caption["language"] for caption in row["captions"]}, {"en", "zh"})
            self.assertEqual(row["output_size"], [96, 64])
            self.assertFalse(row["resized"] or row["cropped"] or row["padded"])
            destination = Path(row["output_image"])
            self.assertTrue(destination.is_symlink())
            self.assertEqual(dataset.file_sha256(destination), row["source_sha256"])
        self.assertEqual(original, {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.paths})
        prompts = [json.loads(line) for line in (output / "eval_prompts.jsonl").read_text().splitlines()]
        self.assertEqual([row["language"] for row in prompts], ["zh", "en"])
        self.assertTrue(all("width" not in row and row["source_width"] == 96 for row in prompts))
        self.assertFalse(any("disney" in row["prompt"].lower() for row in prompts))
        source_index = [json.loads(line) for line in (output / "source_index.jsonl").read_text().splitlines()]
        self.assertEqual(len(source_index), 9)
        self.assertEqual(sum(len(row["source_records"]) for row in source_index), 18)

    def test_same_seed_reproduces_split_independent_of_metadata_order(self):
        first_output, first_report, first = self.build("one")
        metadata = json.loads(self.meta.read_text())
        dataset.write_json(self.meta, dict(reversed(list(metadata.items()))))
        second_output, second_report, second = self.build("two")
        self.assertEqual(
            [(row["source"], row["split"]) for row in first], [(row["source"], row["split"]) for row in second]
        )
        self.assertEqual(first_report["annotation_order"], second_report["annotation_order"])
        for split in ("train", "val"):
            path = first_output / split / "annotations.jsonl"
            self.assertEqual(path.read_bytes(), (second_output / split / "annotations.jsonl").read_bytes())
            self.assertEqual(dataset.file_sha256(path), first_report["annotation_order"][split]["sha256"])

    def test_record_shuffle_preserves_bilingual_pairs_and_mixes_fixed_worker_shards(self):
        records = [
            {"id": f"image_{index:04d}_{language}", "image": f"{index}.png", "language": language}
            for index in range(64)
            for language in ("en", "zh")
        ]
        shuffled = dataset.shuffle_annotations(records, 20261128, "val")
        self.assertCountEqual(shuffled, records)
        self.assertNotEqual(shuffled, records)
        self.assertEqual(shuffled, dataset.shuffle_annotations(list(reversed(records)), 20261128, "val"))
        self.assertEqual(shuffled, dataset.shuffle_annotations(shuffled, 20261128, "val"))
        self.assertNotEqual(shuffled, dataset.shuffle_annotations(records, 20261128, "train"))
        self.assertEqual(len({row["image"] for row in shuffled}), 64)
        # DP8 x two workers uses fixed modulo-16 record sharding. The chosen
        # seed must not leave these production-sized shards monolingual.
        for worker in range(16):
            self.assertEqual({row["language"] for row in shuffled[worker::16]}, {"en", "zh"})

    def test_pixel_duplicates_in_different_files_cannot_leak_across_split(self):
        duplicate = self.images / "duplicate.bmp"
        with Image.open(self.paths[0]) as image:
            image.save(duplicate)
        self.meta = self.make_meta("duplicates", self.paths + [duplicate])
        _, report, rows = self.build(extra=["--train-count", "7", "--validation-count", "2"])
        self.assertEqual(len({row["canonical_rgb_sha256"] for row in rows}), 9)
        self.assertEqual(report["excluded_candidate_count"], 1)
        exclusions = [
            json.loads(line) for line in (self.root / "output/excluded_candidates.jsonl").read_text().splitlines()
        ]
        self.assertEqual(exclusions[0]["reason"], "duplicate_visible_pixels")
        self.assertNotEqual(dataset.file_sha256(duplicate), dataset.file_sha256(self.paths[0]))

    def test_multiple_metadata_and_symlink_aliases_preserve_all_caption_sources(self):
        alias = self.images / "alias.png"
        alias.symlink_to(self.paths[0])
        other_meta = self.make_meta("second", [alias])
        sources, _, _ = dataset.read_sources([str(self.meta), str(other_meta)])
        self.assertEqual(len(sources), 9)
        self.assertEqual(len(sources[str(self.paths[0])]), 4)
        _, report, _ = self.build(extra=["--input-meta", str(other_meta)])
        self.assertEqual(report["source_unique_paths"], 9)
        self.assertEqual(report["source_caption_records"], 20)

    def test_bad_image_is_excluded_and_sampling_continues_to_requested_count(self):
        shuffled = sorted(str(path) for path in self.paths)
        random.Random(17).shuffle(shuffled)
        Path(shuffled[0]).write_bytes(b"broken image")
        _, report, rows = self.build()
        self.assertEqual(len(rows), 6)
        self.assertEqual(report["excluded_candidate_count"], 1)
        self.assertEqual(report["candidate_paths_visited"], 7)
        self.assertFalse(any(row["source"] == shuffled[0] for row in rows))

    def test_alpha_normalization_keeps_aspect_ratio_and_source_bytes(self):
        path = self.paths[0]
        image = Image.new("RGBA", (96, 64), (255, 0, 255, 0))
        image.putpixel((48, 32), (255, 0, 0, 255))
        image.save(path)
        before = dataset.file_sha256(path)
        _, _, rows = self.build(extra=["--train-count", "7", "--validation-count", "2"])
        row = next(row for row in rows if row["source"] == str(path))
        self.assertEqual(row["output_size"], [96, 64])
        self.assertFalse(Path(row["output_image"]).is_symlink())
        with Image.open(row["output_image"]) as actual:
            self.assertEqual(actual.mode, "RGB")
            self.assertEqual(actual.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(actual.getpixel((48, 32)), (255, 0, 0))
        self.assertEqual(before, dataset.file_sha256(path))

    def test_explicit_non_square_eval_prompts_are_preserved(self):
        prompts = self.root / "eval.jsonl"
        supplied = {"id": "novel_zh", "prompt": "新构图，线描风格", "seed": 123, "width": 2496, "height": 1664}
        dataset.write_jsonl(prompts, [supplied])
        output, report, _ = self.build(extra=["--eval-prompts-jsonl", str(prompts), "--copy-images"])
        self.assertEqual(json.loads((output / "eval_prompts.jsonl").read_text()), supplied)
        self.assertTrue(report["evaluation_prompts_have_output_dimensions"])
        self.assertEqual(report["operations"], {"copy_original_bytes": 6})

    def test_native_size_annotation_delegates_without_resizing_sources(self):
        output = self.root / "native"
        args = dataset.parse_args(
            [
                "--input-meta",
                str(self.meta),
                "--output-dir",
                str(output),
                "--dataset-name",
                "native_test",
                "--train-count",
                "4",
                "--validation-count",
                "2",
                "--target-pixels",
                "4194304",
            ]
        )
        resizer = Mock(return_value=(1664, 2496))
        report = dataset.build_dataset(args, native_resizer=resizer)
        self.assertEqual(resizer.call_count, 6)
        resizer.assert_called_with(64, 96, factor=32, min_pixels=int(0.97 * 4194304), max_pixels=4194304)
        self.assertEqual(report["native_target_dimensions"], {"2496x1664": 6})
        self.assertEqual(report["selected_output_dimensions"], {"96x64": 6})
        self.assertEqual(report["operations"], {"symlink_original_bytes": 6})
        prompts = [json.loads(line) for line in (output / "eval_prompts.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["width"] == 2496 and row["height"] == 1664 for row in prompts))

    def test_insufficient_unique_images_fail_without_publishing_partial_dataset(self):
        for path in self.paths[1:]:
            path.write_bytes(self.paths[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "distinct decodable"):
            self.build()
        self.assertFalse((self.root / "output").exists())
        self.assertFalse(list(self.root.glob(".output.preparing-*")))

    def test_existing_output_and_oversized_contact_sheet_are_rejected(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "fresh output"):
            self.build()
        with self.assertRaisesRegex(ValueError, "between 0 and 64"):
            self.build("other", extra=["--contact-sheet-count", "65"])


if __name__ == "__main__":
    unittest.main()
