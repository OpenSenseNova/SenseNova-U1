import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "training/tools/summarize_lora_style.py"
spec = importlib.util.spec_from_file_location("summarize_lora_style", SCRIPT)
report_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_tool)


class LoRAStyleReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sample = {
            "id": "portrait_01",
            "category": "heldout_caption",
            "prompt": "A cartoon sticker of a woman in a blue coat.",
            "seed": 20261128,
            "width": 2048,
            "height": 2048,
            "reference_image": str(self.root / "reference.png"),
        }
        Image.new("RGB", (2048, 2048), (80, 100, 120)).save(self.root / "reference.png")
        self.prompts = self.root / "prompts.jsonl"
        self.prompts.write_text(json.dumps(self.sample) + "\n")
        annotations = self.root / "annotations.jsonl"
        annotations.write_text(json.dumps({"image": "reference.png"}) + "\n")
        self.train_meta = self.root / "train_meta.json"
        self.train_meta.write_text(json.dumps({"train": {"root": str(self.root), "annotation": str(annotations)}}))
        self.base_dir = self.root / "baseline"
        self.adapted_dir = self.root / "adapted"
        self.base_dir.mkdir()
        self.adapted_dir.mkdir()
        self.adapter = self.root / "lora.safetensors"
        self.adapter.write_bytes(b"fixture adapter")
        common = {
            "sample": self.sample,
            "model_path": str(self.root / "base_model"),
            "model_revision": {"repo_id": "sensenova/SenseNova-U1.6-8B-MoT", "revision": "a" * 40},
            "versions": {"torch": "2.8.0", "transformers": "4.57.6"},
            "num_steps": 50,
            "cfg_scale": 4.0,
            "timestep_shift": 3.0,
            "attn_backend": "sdpa",
            "prompt_enhancement": False,
        }
        self.base_meta = dict(common, adapter=None, adapter_sha256=None)
        self.adapted_meta = dict(
            common, adapter=str(self.adapter), adapter_sha256=hashlib.sha256(self.adapter.read_bytes()).hexdigest()
        )
        for directory, metadata, color in (
            (self.base_dir, self.base_meta, (0, 0, 0)),
            (self.adapted_dir, self.adapted_meta, (64, 64, 64)),
        ):
            image_path = directory / "portrait_01.png"
            Image.new("RGB", (2048, 2048), color).save(image_path)
            metadata["image_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        self.write_metadata()

    def write_metadata(self):
        (self.base_dir / "portrait_01.json").write_text(json.dumps(self.base_meta))
        (self.adapted_dir / "portrait_01.json").write_text(json.dumps(self.adapted_meta))

    def summarize(self):
        argv = [
            str(SCRIPT),
            "--prompts",
            str(self.prompts),
            "--baseline",
            str(self.base_dir),
            "--adapted",
            str(self.adapted_dir),
            "--train-meta",
            str(self.train_meta),
            "--output-dir",
            str(self.root / "report"),
        ]
        with patch("sys.argv", argv), redirect_stdout(StringIO()):
            report_tool.main()
        return json.loads((self.root / "report/comparison_report.json").read_text())

    def test_real_2048_fixture_writes_sheet_and_auditable_pixel_effect(self):
        report = self.summarize()
        self.assertTrue(report["visual_review_required"])
        self.assertEqual(len(report["samples"]), 1)
        self.assertEqual(len(report["sheets"]), 1)
        self.assertAlmostEqual(report["samples"][0]["mean_absolute_pixel_change"], 64 / 255, places=6)
        with Image.open(report["sheets"][0]) as image:
            self.assertEqual(image.size, (1344, 518))
            image.verify()

    def test_portrait_comparison_uses_prompt_dimensions_without_square_crop(self):
        self.sample.update(width=1664, height=2496)
        self.prompts.write_text(json.dumps(self.sample) + "\n")
        for directory, metadata in ((self.base_dir, self.base_meta), (self.adapted_dir, self.adapted_meta)):
            path = directory / "portrait_01.png"
            Image.new("RGB", (1664, 2496), (20, 40, 60)).save(path)
            metadata["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_metadata()
        report = self.summarize()
        self.assertEqual(report["samples"][0]["image_size"], [1664, 2496])

    def test_rejects_different_prompt_seed_or_sampling_settings(self):
        original = copy.deepcopy(self.adapted_meta)
        for key, value in (("prompt", "a different prompt"), ("seed", 999)):
            with self.subTest(key=key):
                self.adapted_meta = copy.deepcopy(original)
                self.adapted_meta["sample"][key] = value
                self.write_metadata()
                with self.assertRaises(ValueError):
                    self.summarize()
        for key, value in (("num_steps", 20), ("cfg_scale", 2.0), ("timestep_shift", 1.0), ("attn_backend", "flash")):
            with self.subTest(key=key):
                self.adapted_meta = dict(original, **{key: value})
                self.write_metadata()
                with self.assertRaises(ValueError):
                    self.summarize()

    def test_rejects_both_renders_using_stale_prompt_or_seed(self):
        for key, value in (("prompt", "stale prompt"), ("seed", 123)):
            with self.subTest(key=key):
                stale = dict(self.sample, **{key: value})
                self.base_meta["sample"] = stale
                self.adapted_meta["sample"] = stale
                self.write_metadata()
                with self.assertRaises(ValueError):
                    self.summarize()

    def test_rejects_tampered_images_despite_matching_sidecars(self):
        Image.new("RGB", (2048, 2048), (255, 0, 0)).save(self.adapted_dir / "portrait_01.png")
        with self.assertRaises(ValueError):
            self.summarize()

    def test_rejects_adapted_render_without_lora(self):
        self.adapted_meta.update(adapter=None, adapter_sha256=None)
        self.write_metadata()
        with self.assertRaises(ValueError):
            self.summarize()

    def test_rejects_baseline_render_with_adapter(self):
        self.base_meta.update(adapter=self.adapted_meta["adapter"], adapter_sha256=self.adapted_meta["adapter_sha256"])
        self.write_metadata()
        with self.assertRaises(ValueError):
            self.summarize()

    def test_rejects_different_runtime_or_prompt_enhancement(self):
        original = dict(self.adapted_meta)
        for key, value in (
            ("versions", {"torch": "2.5.1", "transformers": "4.43.4"}),
            ("prompt_enhancement", True),
            ("model_path", str(self.root / "different_model")),
        ):
            with self.subTest(key=key):
                self.adapted_meta = dict(original, **{key: value})
                self.write_metadata()
                with self.assertRaises(ValueError):
                    self.summarize()

    def test_rejects_wrong_image_resolution(self):
        path = self.adapted_dir / "portrait_01.png"
        Image.new("RGB", (512, 512), (64, 64, 64)).save(path)
        self.adapted_meta["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_metadata()
        with self.assertRaises(ValueError):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
