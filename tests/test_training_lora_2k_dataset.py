import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

SCRIPT = Path(__file__).resolve().parents[1] / "training/tools/prepare_lora_2k_dataset.py"
spec = importlib.util.spec_from_file_location("prepare_lora_2k_dataset", SCRIPT)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class LoRA2KDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        images = self.root / "source/images"
        images.mkdir(parents=True)
        self.records = []
        for index in range(5):
            image = Image.new("RGBA", (12, 8), (255, 0, 255, 0))
            ImageDraw.Draw(image).rectangle((index, 2, index + 4, 6), fill=(index * 40, 100, 40, 255))
            name = f"{index}.png"
            image.save(images / name)
            self.records.append({"id": name, "image": name, "conversations": [{"from": "human", "value": name}]})
        self.annotations = self.root / "source/annotations.jsonl"
        self.write_annotations()
        self.meta = self.root / "source/meta.json"
        self.meta.write_text(json.dumps({"test": {"root": "images", "annotation": "annotations.jsonl"}}))

    def write_annotations(self):
        self.annotations.write_text("".join(json.dumps(record) + "\n" for record in self.records))

    def prepare(self, name="output", extra=()):
        output = self.root / name
        args = dataset.parse_args(
            [
                "--input-meta",
                str(self.meta),
                "--output-dir",
                str(output),
                "--validation-count",
                "2",
                "--size",
                "32",
                "--near-duplicate-distance",
                "-1",
                *extra,
            ]
        )
        summary = dataset.prepare(args)
        manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
        return summary, manifest

    def test_alpha_padding_and_resize_preserve_source(self):
        source = self.root / "source/images/0.png"
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        summary, manifest = self.prepare()
        row = next(row for row in manifest if row["id"] == "0.png")
        with Image.open(row["output_image"]) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (32, 32))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((31, 16)), (255, 255, 255))
        self.assertEqual(row["resized_size"], [32, 21])
        self.assertEqual(row["pad_offset"], [0, 5])
        self.assertEqual(before, hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(summary["split_counts"], {"train": 3, "val": 2})
        self.assertEqual(summary["transparent_count"], 5)

    def test_split_is_reproducible_and_exact_duplicates_are_removed(self):
        source = self.root / "source/images"
        (source / "duplicate.png").write_bytes((source / "0.png").read_bytes())
        self.records.append(dict(self.records[0], id="duplicate.png", image="duplicate.png"))
        self.write_annotations()
        first, rows1 = self.prepare("one")
        _, rows2 = self.prepare("two")
        self.assertEqual(first["unique_count"], 5)
        self.assertEqual(first["excluded_exact_duplicates"][0]["id"], "duplicate.png")
        self.assertEqual({row["id"]: row["split"] for row in rows1}, {row["id"]: row["split"] for row in rows2})
        hashes = {
            split: {row["composited_rgb_sha256"] for row in rows1 if row["split"] == split}
            for split in ("train", "val")
        }
        self.assertFalse(hashes["train"] & hashes["val"])

    def test_explicit_split_caption_overrides_and_eval_controls(self):
        holdout = self.root / "holdout.json"
        holdout.write_text(json.dumps(["1.png", "3.png"]))
        captions = self.root / "captions.json"
        captions.write_text(json.dumps({row["id"]: "new caption " + row["id"] for row in self.records}))
        _, rows = self.prepare(extra=["--validation-ids-json", str(holdout), "--captions-json", str(captions)])
        self.assertEqual({row["id"] for row in rows if row["split"] == "val"}, {"1.png", "3.png"})
        self.assertTrue(all(row["caption"].startswith("new caption") for row in rows))
        prompts = [json.loads(line) for line in (self.root / "output/eval_prompts.jsonl").read_text().splitlines()]
        self.assertEqual(sum(row["category"] == "no_trigger_control" for row in prompts), 2)
        self.assertEqual(sum(row["category"] == "novel_composition" for row in prompts), 6)
        self.assertTrue(
            all(row["width"] == 32 and row["height"] == 32 and isinstance(row["seed"], int) for row in prompts)
        )

    def test_symlinked_sources_are_supported(self):
        target = self.root / "raw.png"
        image = self.root / "source/images/0.png"
        image.rename(target)
        image.symlink_to(target)
        self.prepare()
        self.assertTrue(image.is_symlink())

    def test_near_duplicate_groups_cannot_cross_explicit_split(self):
        image_path = self.root / "source/images/near.png"
        with Image.open(self.root / "source/images/0.png") as image:
            ImageDraw.Draw(image).rectangle((0, 2, 4, 6), fill=(1, 100, 40, 255))
            image.save(image_path)
        self.records.append(dict(self.records[0], id="near.png", image="near.png"))
        self.write_annotations()
        holdout = self.root / "holdout.json"
        holdout.write_text(json.dumps(["0.png", "1.png"]))
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            self.prepare(extra=["--near-duplicate-distance", "0", "--validation-ids-json", str(holdout)])

    def test_nonempty_output_is_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.prepare()

    def test_corrupt_source_fails_before_creating_output(self):
        (self.root / "source/images/0.png").write_bytes(b"not an image")
        with self.assertRaises(OSError):
            self.prepare()
        self.assertFalse((self.root / "output").exists())


if __name__ == "__main__":
    unittest.main()
