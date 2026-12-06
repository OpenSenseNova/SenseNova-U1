"""CPU regressions for the training-to-inference adapter boundary."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def _load_file_module(name, path):
    # Neither the training package nor inference model dependencies are needed.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exporter = _load_file_module("training_lora_export", ROOT / "training/tools/export_lora_to_hf.py")
loader = _load_file_module("inference_lora_loader", ROOT / "src/sensenova_u1/utils/lora.py")

# Explicit fixture paths verify the public inference model layout, independently
# of the exporter's source mapping table. Include different projection shapes.
TARGETS = (
    ("attention.wq_mot_gen", "self_attn.q_proj_mot_gen", 3, 4),
    ("attention.wk_mot_gen", "self_attn.k_proj_mot_gen", 3, 2),
    ("attention.wv_mot_gen", "self_attn.v_proj_mot_gen", 3, 2),
    ("attention.wo_mot_gen", "self_attn.o_proj_mot_gen", 4, 3),
    ("feed_forward_mot_gen.w1", "mlp_mot_gen.gate_proj", 3, 6),
    ("feed_forward_mot_gen.w2", "mlp_mot_gen.down_proj", 6, 3),
    ("feed_forward_mot_gen.w3", "mlp_mot_gen.up_proj", 3, 6),
)


def _fixture():
    state = {}
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    expected = {}
    for layer_idx in (0, 2):
        layer = model.language_model.model.layers[layer_idx]
        layer.self_attn = nn.Module()
        layer.mlp_mot_gen = nn.Module()
        for source, target, in_features, out_features in TARGETS:
            # AMP-wrapped and unwrapped checkpoints are both supported.
            prefix = "model." if layer_idx == 0 else ""
            source = f"{prefix}language_model.layers.{layer_idx}.{source}"
            module_path = f"language_model.model.layers.{layer_idx}.{target}"
            parent, name = target.split(".")
            linear = nn.Linear(in_features, out_features, bias=False)
            with torch.no_grad():
                linear.weight.fill_(0.25)
            setattr(getattr(layer, parent), name, linear)
            a = torch.arange(2 * in_features, dtype=torch.float32).reshape(2, in_features) / 10
            b = torch.arange(2 * out_features, dtype=torch.float32).reshape(out_features, 2) / 10
            state[f"{source}.lora_A.weight"] = a
            state[f"{source}.lora_B.weight"] = b
            expected[module_path] = (a, b)
    return state, model, expected


class TrainingLoRAExportTest(unittest.TestCase):
    def _export(self, folder, state, config, *args):
        src, tgt = Path(folder) / "lora_state.pt", Path(folder) / "adapter"
        torch.save({"lora_state_dict": state, "lora_config": config}, src)
        exporter.main(["--src", str(src), "--tgt", str(tgt), *args])
        return tgt

    def test_native_export_matches_training_delta_through_real_inference_loader(self):
        state, model, expected = _fixture()
        alpha, rank = 5.5, 2  # Non-unit scale catches missing alpha and int truncation.
        with tempfile.TemporaryDirectory() as folder:
            tgt = self._export(folder, state, {"r": rank, "alpha": alpha}, "--format", "native")
            self.assertFalse((tgt / "adapter_config.json").exists())
            native_state = load_file(tgt / "lora.safetensors")
            self.assertEqual(len(native_state), 3 * len(expected))
            loader.load_and_merge_lora_weight_from_safetensors(model, str(tgt / "lora.safetensors"))
            for path, (a, b) in expected.items():
                with self.subTest(path=path):
                    self.assertEqual(native_state[f"diffusion_model.{path}.alpha"].item(), alpha)
                    torch.testing.assert_close(model.get_submodule(path).weight, 0.25 + (alpha / rank) * (b @ a))

    def test_peft_default_maps_config_and_tensors_to_same_hf_targets(self):
        state, model, expected = _fixture()
        with tempfile.TemporaryDirectory() as folder:
            tgt = self._export(folder, state, {"r": 2, "alpha": 5.5, "dropout": 0.1})
            self.assertFalse((tgt / "lora.safetensors").exists())
            config = json.loads((tgt / "adapter_config.json").read_text())
            tensors = load_file(tgt / "adapter_model.safetensors")
            self.assertEqual(config["target_modules"], sorted(expected))
            self.assertEqual(config["r"], 2)
            self.assertEqual(config["lora_alpha"], 5.5)
            self.assertEqual(config["lora_dropout"], 0.1)
            self.assertEqual(len(tensors), 2 * len(expected))
            for path, (a, b) in expected.items():
                self.assertIsInstance(model.get_submodule(path), nn.Linear)
                torch.testing.assert_close(tensors[f"base_model.model.{path}.lora_A.weight"], a)
                torch.testing.assert_close(tensors[f"base_model.model.{path}.lora_B.weight"], b)

    def test_both_formats_are_written(self):
        state, _, _ = _fixture()
        with tempfile.TemporaryDirectory() as folder:
            tgt = self._export(folder, state, {"r": 2, "alpha": 4}, "--format", "both")
            self.assertEqual(
                {path.name for path in tgt.iterdir()},
                {"adapter_config.json", "adapter_model.safetensors", "lora.safetensors"},
            )

    def test_unsupported_targets_fail_before_writing_adapter(self):
        for target in (
            "language_model.layers.0.attention.wq",
            "language_model.layers.0.feed_forward.w1",
            "language_model.layers.0.feed_forward_mot_gen.moe_layer.experts.wrapped_experts.0.w1",
            "fm_modules.fm_head.0",
            "language_model.layers.0.attention.wq_mot_gen_extra",
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                state = {f"{target}.lora_{side}.weight": torch.ones(2, 2) for side in ("A", "B")}
                with self.assertRaisesRegex(ValueError, "Unsupported LoRA target"):
                    self._export(folder, state, {"r": 2, "alpha": 4})
                self.assertFalse((Path(folder) / "adapter").exists())

    def test_invalid_pair_and_scaling_metadata_fail_before_writing(self):
        module = "language_model.layers.0.attention.wq_mot_gen"
        pair = {f"{module}.lora_{side}.weight": torch.ones(2, 2) for side in ("A", "B")}
        cases = (
            ({f"{module}.lora_A.weight": torch.ones(2, 2)}, {"r": 2, "alpha": 4}, "missing its paired"),
            (pair, {"r": 3, "alpha": 4}, "rank/shape mismatch"),
            (pair, {"r": 2}, "lora_config.alpha"),
            (pair, {"r": 0, "alpha": 4}, "positive integer"),
            (pair, {"r": 2, "alpha": float("nan")}, "alpha must be finite"),
            (pair, {"r": 2, "alpha": 4, "dropout": 1.0}, "dropout must be"),
        )
        for state, config, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(ValueError, message):
                    self._export(folder, state, config)
                self.assertFalse((Path(folder) / "adapter").exists())

    def test_duplicate_or_unexpected_keys_are_not_silently_discarded(self):
        key = "language_model.layers.0.attention.wq_mot_gen.lora_A.weight"
        with self.assertRaisesRegex(ValueError, "Multiple checkpoint keys"):
            exporter._remap_to_peft({key: torch.ones(2, 2), f"model.{key}": torch.ones(2, 2)})
        with self.assertRaisesRegex(ValueError, "Unexpected key"):
            exporter._remap_to_peft({"not_a_lora": torch.ones(2, 2)})
        with self.assertRaisesRegex(ValueError, "floating-point matrix"):
            exporter._remap_to_peft({key: torch.ones(2)})


if __name__ == "__main__":
    unittest.main()
