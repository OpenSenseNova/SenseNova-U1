import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "training/tools/prepare_lora_dataset.py"
spec = importlib.util.spec_from_file_location("prepare_lora_dataset", SCRIPT_PATH)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class TrainingLoRADatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write_sample(self, directory, color, caption, name="sample.png"):
        image = directory / name
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color).save(image)
        image.with_suffix(".txt").write_text(caption, encoding="utf-8")
        return image

    def build(self, source, output, symlink=True):
        args = ["--image_dir", str(source), "--output_dir", str(output), "--trigger_word", "custom style"]
        if not symlink:
            args.append("--no_symlink")
        dataset.build_dataset(dataset._parse_args(args))
        return [json.loads(line) for line in (output / "annotations.jsonl").read_text().splitlines()]

    def assert_pixel(self, path, expected):
        with Image.open(path) as image:
            self.assertEqual(image.getpixel((0, 0)), expected)

    def test_rerun_refreshes_image_and_caption_after_source_changes(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink):
                source = self.directory / f"source-{symlink}"
                output = self.directory / f"output-{symlink}"
                self.write_sample(source, "red", "red square")
                self.build(source, output, symlink=symlink)

                self.write_sample(source, "blue", "blue square")
                records = self.build(source, output, symlink=symlink)

                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["conversations"][0]["value"], "custom style. blue square")
                self.assert_pixel(output / "images/sample.png", (0, 0, 255))
                self.assertEqual((output / "images/sample.png").is_symlink(), symlink)

    def test_reusing_output_with_new_source_and_copy_mode_preserves_old_source(self):
        first_source = self.directory / "first"
        second_source = self.directory / "second"
        original = self.write_sample(first_source, "red", "old caption")
        self.write_sample(second_source, "blue", "new caption")
        for first_symlink in (False, True):
            for second_symlink in (False, True):
                with self.subTest(first_symlink=first_symlink, second_symlink=second_symlink):
                    output = self.directory / f"output-{first_symlink}-{second_symlink}"
                    self.build(first_source, output, symlink=first_symlink)

                    records = self.build(second_source, output, symlink=second_symlink)

                    self.assert_pixel(output / "images/sample.png", (0, 0, 255))
                    self.assert_pixel(original, (255, 0, 0))
                    self.assertEqual(records[0]["conversations"][0]["value"], "custom style. new caption")
                    self.assertEqual((output / "images/sample.png").is_symlink(), second_symlink)

    def test_broken_destination_symlink_is_replaced(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink):
                source = self.directory / "source"
                self.write_sample(source, "blue", "blue square")
                output = self.directory / f"output-{symlink}"
                destination = output / "images/sample.png"
                destination.parent.mkdir(parents=True)
                destination.symlink_to(self.directory / "missing.png")

                records = self.build(source, output, symlink=symlink)

                self.assertEqual(len(records), 1)
                self.assert_pixel(destination, (0, 0, 255))

    def test_symlink_failure_falls_back_to_refreshing_a_copy(self):
        source = self.directory / "source"
        output = self.directory / "output"
        self.write_sample(source, "red", "red square")
        self.build(source, output, symlink=False)
        self.write_sample(source, "blue", "blue square")

        with patch.object(dataset.os, "symlink", side_effect=OSError("unsupported")):
            records = self.build(source, output)

        self.assertEqual(len(records), 1)
        self.assert_pixel(output / "images/sample.png", (0, 0, 255))
        self.assertFalse((output / "images/sample.png").is_symlink())

    def test_nested_output_is_excluded_on_first_run_and_reruns(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink):
                source = self.directory / f"source-{symlink}"
                output = source / "prepared"
                self.write_sample(source, "red", "red square", "nested/sample.png")
                # Exclude the complete output tree, not just its images/ folder.
                self.write_sample(output, "blue", "generated preview", "preview.png")
                for _ in range(2):
                    records = self.build(source, output, symlink=symlink)

                    self.assertEqual([record["image"] for record in records], ["nested/sample.png"])
                    self.assertEqual(records[0]["conversations"][0]["value"], "custom style. red square")
                    self.assert_pixel(output / "images/nested/sample.png", (255, 0, 0))
                    meta = json.loads((output / "lora_style_meta.json").read_text())
                    self.assertEqual(meta["lora_style"]["length"], 1)

    def test_identical_input_and_output_is_rejected_before_writing(self):
        source = self.directory / "source"
        original = self.write_sample(source, "red", "red square")

        with self.assertRaisesRegex(SystemExit, "must be different directories"):
            self.build(source, source)

        self.assertFalse((source / "images").exists())
        self.assert_pixel(original, (255, 0, 0))

    def test_output_images_tree_cannot_contain_source_images(self):
        for source_suffix in ("images", "images/nested"):
            with self.subTest(source_suffix=source_suffix):
                output = self.directory / source_suffix.replace("/", "-")
                source = output / source_suffix
                original = self.write_sample(source, "red", "red square")

                with self.assertRaisesRegex(SystemExit, "would overwrite source images"):
                    self.build(source, output)

                self.assertFalse((output / "annotations.jsonl").exists())
                self.assert_pixel(original, (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
