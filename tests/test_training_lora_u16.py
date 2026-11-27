"""CPU regressions for U1.6 compatibility and aspect-preserving 2K-area inputs.

The fixture is the official config at revision
b641e964da3ff6f39a9d8677b92bbd5312ce82c7 (no model weights).
"""

import ast
import importlib.util
import json
import math
import os
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
spec = importlib.util.spec_from_file_location(
    "u16_compatibility", TRAINING / "sensenovavl/utils/model_compatibility.py"
)
compatibility = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compatibility)


def definitions(path, names, namespace):
    tree = ast.parse((TRAINING / path).read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            nodes.extend(child for child in node.body if getattr(child, "name", None) in names)
        elif getattr(node, "name", None) in names:
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class U16ConfigurationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.hf_config = json.loads((ROOT / "tests/fixtures/sensenovau16_config.json").read_text())
        (self.folder / "config.json").write_text(json.dumps(self.hf_config))

    def launcher_environment(self, **overrides):
        capture = self.folder / "environment.json"
        python = self.folder / "capture.py"
        python.write_text(
            "#!/usr/bin/env python3\nimport json, os\njson.dump(dict(os.environ), open(os.environ['CAPTURE'], 'w'))\n"
        )
        python.chmod(0o755)
        env = {
            "PATH": os.environ["PATH"],
            "MODEL_NAME_OR_PATH": str(self.folder),
            "mm_data_path": str(self.folder / "train.json"),
            "PYTHON_BIN": str(python),
            "CAPTURE": str(capture),
            **overrides,
        }
        subprocess.run(["bash", str(TRAINING / "shell/train_u1/U1.6_8B_lora.sh")], env=env, check=True)
        return json.loads(capture.read_text())

    def load_config(self, env):
        def env_bool(name, default=False):
            return env.get(name, str(default)).lower() in ("1", "true", "yes", "y", "on")

        namespace = {"env_bool": env_bool, "validate_u16_base_config": compatibility.validate_u16_base_config}
        for name in ("sensenovau1_8b_mot_sft.py", "sensenovau1_6_8b_mot_lora.py"):
            path = TRAINING / "configs/sensenovavl_qwen3_gen" / name
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
            with mock.patch.dict(os.environ, env, clear=True):
                exec(compile(tree, str(path), "exec"), namespace)
        return namespace

    def test_launcher_and_config_match_published_architecture_and_exact_resolution(self):
        env = self.launcher_environment(
            checkpoint_every="25", total_steps="900", VAL_DATA_META="heldout.json", LORA_RESOLUTION_MODE="square_crop"
        )
        config = self.load_config(env)
        self.assertEqual(env["VAL_DATA_META"], "heldout.json")
        self.assertEqual(config["data"]["fixed_image_size_gen"], (2048, 2048))
        self.assertEqual(config["IMAGE_TOKENS"], 4096)
        self.assertEqual(config["data"]["num_images_expected"], 1)
        self.assertEqual(config["model"]["num_layers"], 42)
        self.assertTrue(config["model"]["use_pixel_head"])
        self.assertEqual(config["model"]["noise_scale_max_value"], 16)
        self.assertEqual(config["model"]["vit_cfg"]["num_hidden_layers"], 0)
        self.assertFalse(config["model"]["mot_random_init"])
        self.assertEqual(config["lora"]["r"], 32)
        self.assertEqual(config["ckpt"]["checkpoint_every"], 25)
        self.assertEqual(config["data"]["total_steps"], 900)
        self.assertTrue(config["strict_pretrained_load"])
        self.assertFalse(config["averaged_model"]["enable"])

    def test_native_aspect_ratio_is_default_and_pixel_budget_is_explicit(self):
        config = self.load_config(self.launcher_environment())
        self.assertIsNone(config["data"]["fixed_image_size_gen"])
        self.assertEqual(config["data"]["max_pixels_gen"], 2048**2)
        self.assertEqual(config["data"]["min_pixels_gen"], int(0.97 * 2048**2))
        self.assertEqual(config["IMAGE_TOKENS"], 4096)
        with self.assertRaisesRegex(ValueError, "LORA_RESOLUTION_MODE"):
            self.load_config(self.launcher_environment(LORA_RESOLUTION_MODE="unknown"))

    def test_wrong_frozen_base_and_insufficient_token_budget_are_rejected(self):
        for key, value in (("use_pixel_head", False), ("noise_scale_max_value", 8)):
            with self.subTest(key=key):
                wrong = {**self.hf_config, key: value}
                (self.folder / "config.json").write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError, "Incompatible U1.6"):
                    compatibility.validate_u16_base_config(self.folder)
        (self.folder / "config.json").write_text(json.dumps(self.hf_config))
        with self.assertRaisesRegex(ValueError, "Sequence budgets must fit"):
            self.load_config(self.launcher_environment(seq_len="4096", max_sample_tokens="4096"))

    def test_model_configuration_is_identical_to_existing_u15_implementation(self):
        env = self.launcher_environment()
        current = self.load_config(env)
        existing = {"env_bool": lambda name, default=False: env.get(name, str(default)).lower() == "true"}
        path = TRAINING / "configs/sensenovavl_qwen3_gen/sensenovau1_5_8b_mot_pt.py"
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
        with mock.patch.dict(os.environ, env, clear=True):
            exec(compile(tree, str(path), "exec"), existing)
        self.assertEqual(current["model"], existing["model"])


class U16ResolutionTests(unittest.TestCase):
    def test_native_area_resize_retains_all_four_corners_and_original_composition(self):
        namespace = {"Image": Image, "math": math}
        definitions(
            "sensenovavl/data/dataset.py",
            {
                "smart_resize",
                "dynamic_preprocess_native_resolution",
                "round_by_factor",
                "floor_by_factor",
                "ceil_by_factor",
            },
            namespace,
        )
        colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
        for source_size, expected_size in (
            ((1360, 2048), (1664, 2496)),
            ((2048, 1360), (2496, 1664)),
            ((2048, 2048), (2048, 2048)),
        ):
            image = Image.new("RGB", source_size, "white")
            w, h = source_size
            for box, color in zip(
                ((0, 0, 100, 100), (w - 100, 0, w, 100), (0, h - 100, 100, h), (w - 100, h - 100, w, h)), colors
            ):
                image.paste(color, box)
            resized = namespace["dynamic_preprocess_native_resolution"](
                image, min_pixels=int(0.97 * 2048**2), max_pixels=2048**2
            )
            self.assertEqual(resized.size, expected_size)
            rw, rh = resized.size
            self.assertLess(abs((rw / rh) / (w / h) - 1), 0.004)
            self.assertLessEqual(rw * rh, 2048**2)
            self.assertGreaterEqual(rw * rh, 0.97 * 2048**2)
            self.assertEqual(
                tuple(resized.getpixel(xy) for xy in ((0, 0), (rw - 1, 0), (0, rh - 1), (rw - 1, rh - 1))), colors
            )

    def test_real_dataset_path_crops_portrait_and_landscape_to_exact_2k(self):
        namespace = {"Image": Image, "math": math, "os": os, "deepcopy": deepcopy}
        definitions(
            "sensenovavl/data/dataset.py",
            {
                "_resize_and_center_crop",
                "resize_crop_from_candidates",
                "smart_resize",
                "dynamic_preprocess_native_resolution",
                "round_by_factor",
                "floor_by_factor",
                "ceil_by_factor",
            },
            namespace,
        )
        definitions("sensenovavl/data/multimodal_dataset.py", {"multi_modal_get_item"}, namespace)

        class ImageObserved(Exception):
            pass

        observed = []

        def transform(image):
            observed.append(image.size)
            raise ImageObserved

        namespace["build_transform"] = lambda **kwargs: transform
        for source_size in ((512, 256), (256, 512), (512, 512)):
            for fixed in ((2048, 2048), None):
                with self.subTest(source_size=source_size, fixed=fixed):
                    image = Image.new("RGB", source_size)
                    dataset = SimpleNamespace(
                        dynamic_image_size=True,
                        dynamic_image_version="native_resolution",
                        pad2square=False,
                        is_train=True,
                        image_size=512,
                        typeid2type={0: "mm_t2i"},
                        type_id=0,
                        max_pixels_gen=2048**2,
                        min_pixels_gen=2048**2,
                        root=None,
                        tcs_loader=lambda path: image,
                        ds_name="test",
                        candidate_resolutions_for_gen=[(2048, 2048)],
                        fixed_image_size_gen=fixed,
                        patch_size=16,
                        downsample_ratio=0.5,
                        max_tokens=8192,
                        image_gen_prepare_conv=lambda item, task, paths: (item, paths, [1], [1], [0], False, False),
                    )
                    with self.assertRaises(ImageObserved):
                        namespace["multi_modal_get_item"](dataset, {"image": "image.png"})
                    expected = (
                        fixed
                        or namespace["dynamic_preprocess_native_resolution"](
                            image, min_pixels=2048**2, max_pixels=2048**2
                        ).size
                    )
                    self.assertEqual(observed[-1], expected)


class U16StrictLoadingTests(unittest.TestCase):
    def test_frozen_base_cannot_silently_skip_vision_language_or_pixel_head_weights(self):
        complete = SimpleNamespace(missing_keys=[], unexpected_keys=[])
        incomplete = SimpleNamespace(missing_keys=["weight"], unexpected_keys=[])
        for component in ("vision", "language model", "flow-matching modules"):
            for strict in (True, False):
                with self.subTest(component=component, strict=strict):
                    vision = mock.Mock()
                    vision.state_dict.return_value = {"weight": 1}
                    model = SimpleNamespace(vision_model=vision, language_model=object(), fm_modules=object())
                    namespace = {
                        "gpc": SimpleNamespace(
                            config=SimpleNamespace(
                                model=SimpleNamespace(use_moe=False, moe_location=""),
                                get=lambda key, default: strict,
                            ),
                            is_rank_for_log=lambda: False,
                        ),
                        "_load_hf_checkpoint": lambda folder: {},
                        "_split_state_dict": lambda state: ({} if component == "vision" else {"weight": 1}, {}, {}, {}),
                        "_load_pretrained_hf_vit": lambda *args, **kwargs: complete,
                        "_load_pretrained_hf_llm": lambda **kwargs: (
                            incomplete if component == "language model" else complete
                        ),
                        "load_pretrained_fm_modules": lambda *args, **kwargs: (
                            incomplete if component == "flow-matching modules" else complete
                        ),
                        "sensenovalm_accelerator": SimpleNamespace(empty_cache=lambda: None),
                    }
                    definitions("sensenovavl/utils/checkpoint.py", {"load_pretrained_model"}, namespace)
                    if strict:
                        with self.assertRaisesRegex(RuntimeError, f"Incomplete frozen-base {component}"):
                            namespace["load_pretrained_model"](model, None, None, "checkpoint")
                    else:
                        namespace["load_pretrained_model"](model, None, None, "checkpoint")


if __name__ == "__main__":
    unittest.main()
