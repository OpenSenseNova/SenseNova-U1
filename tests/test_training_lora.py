"""CPU checks for the training, checkpoint and inference boundaries."""

import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load_module(path):
    # Load these standalone modules without initializing the distributed training stack.
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lora = load_module("training/sensenovavl/model/lora.py")
prepare = load_module("training/tools/prepare_lora_dataset.py")
export = load_module("training/tools/export_lora_to_hf.py")
inference = load_module("src/sensenova_u1/utils/lora.py")

PROJECTIONS = {
    "attention.wq_mot_gen": "self_attn.q_proj_mot_gen",
    "attention.wk_mot_gen": "self_attn.k_proj_mot_gen",
    "attention.wv_mot_gen": "self_attn.v_proj_mot_gen",
    "attention.wo_mot_gen": "self_attn.o_proj_mot_gen",
    "feed_forward_mot_gen.w1": "mlp_mot_gen.gate_proj",
    "feed_forward_mot_gen.w2": "mlp_mot_gen.down_proj",
    "feed_forward_mot_gen.w3": "mlp_mot_gen.up_proj",
}


def tiny_model():
    layer = nn.Module()
    layer.attention = nn.Module()
    layer.feed_forward_mot_gen = nn.Module()
    layer.feed_forward = nn.ModuleDict({"w1": nn.Linear(3, 4)})
    for name in PROJECTIONS:
        parent, leaf = name.split(".")
        setattr(layer.get_submodule(parent), leaf, nn.Linear(3, 4, bias=False))
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.layers = nn.ModuleList([layer])
    return model


class TrainingLoRATest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def export_both(self, state):
        src, dst = self.path / "lora_state.pt", self.path / "adapter"
        torch.save({"lora_state_dict": state, "lora_config": {"r": 2, "alpha": 5, "dropout": 0.0}}, src)
        export.main(["--src", str(src), "--tgt", str(dst), "--format", "both", "--base_model_name_or_path", "tiny"])
        return dst

    def test_optimizer_step_and_export_match_inference(self):
        model = tiny_model()
        original = deepcopy(model)
        wrapped = lora.inject_lora(model, r=2, alpha=5)
        self.assertCountEqual(wrapped, [f"language_model.layers.0.{name}" for name in PROJECTIONS])
        state = lora.lora_state_dict(model)
        self.assertEqual(set(state), {name for name, p in model.named_parameters() if p.requires_grad})
        self.assertEqual(len(state), 2 * len(PROJECTIONS))

        x = torch.eye(3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for name in wrapped:
            output = model.get_submodule(name)(x)
            torch.testing.assert_close(output, original.get_submodule(name)(x))
            output.sum().backward()
        optimizer.step()

        # Cover the AMP prefix and a non-unit alpha/r scale through the real inference loader.
        trained = lora.lora_state_dict(model)
        dst = self.export_both({f"model.{k}": v for k, v in trained.items()})
        config = json.loads((dst / "adapter_config.json").read_text())
        self.assertEqual((config["r"], config["lora_alpha"]), (2, 5))
        self.assertCountEqual(
            config["target_modules"], [f"language_model.model.layers.0.{p}" for p in PROJECTIONS.values()]
        )
        peft = load_file(dst / "adapter_model.safetensors")
        layer = nn.Module()
        layer.self_attn, layer.mlp_mot_gen = nn.Module(), nn.Module()
        for source, target in PROJECTIONS.items():
            parent, leaf = target.split(".")
            setattr(layer.get_submodule(parent), leaf, original.language_model.layers[0].get_submodule(source))
        hf = nn.Module()
        hf.language_model = nn.Module()
        hf.language_model.model = nn.Module()
        hf.language_model.model.layers = nn.ModuleList([layer])
        inference.load_and_merge_lora_weight_from_safetensors(hf, str(dst / "lora.safetensors"))
        for source, target in PROJECTIONS.items():
            adapter = model.language_model.layers[0].get_submodule(source)
            self.assertFalse(torch.equal(adapter(x), adapter.base(x)))
            torch.testing.assert_close(layer.get_submodule(target)(x), adapter(x))
            prefix = f"base_model.model.language_model.model.layers.0.{target}"
            for side in ("lora_A", "lora_B"):
                torch.testing.assert_close(peft[f"{prefix}.{side}.weight"], getattr(adapter, side).weight)

    def test_restore_frozen_base_and_adapter_separately(self):
        model, base = tiny_model(), tiny_model()
        wrapped = lora.inject_lora(model, target="gen_attn", r=2, alpha=5)
        self.assertEqual(len(wrapped), 4)
        with lora.require_lora_base_weights(model):
            model.load_state_dict(base.state_dict(), strict=False)
            with self.assertRaises(RuntimeError):
                model.load_state_dict({}, strict=False)
        state = {k: torch.ones_like(v) for k, v in lora.lora_state_dict(model).items()}
        lora.load_lora_state_dict(model, state)
        for name in wrapped:
            torch.testing.assert_close(model.get_submodule(name).base.weight, base.get_submodule(name).weight)
        torch.testing.assert_close(lora.lora_state_dict(model), state)
        state.pop(next(iter(state)))
        with self.assertRaises(RuntimeError):
            lora.load_lora_state_dict(model, state)
        with self.assertRaises(ValueError):
            self.export_both(state)

    def test_reject_invalid_or_ineffective_adapters(self):
        for options in ({"target": "typo"}, {"alpha": 0}, {"r": 0}, {"dropout": -0.1}, {"dropout": 1.0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                lora.inject_lora(tiny_model(), **options)
        with self.assertRaises(ValueError):
            lora.inject_lora(nn.Linear(3, 4))

    def test_prepare_uses_original_image_and_caption(self):
        src, dst = self.path / "images", self.path / "data"
        src.mkdir()
        Image.new("RGB", (32, 64)).save(src / "cat.png")
        (src / "cat.txt").write_text("抱琵琶的猫", encoding="utf-8")
        prepare.main(["--image_dir", str(src), "--output_dir", str(dst)])
        meta = json.loads((dst / "lora_style_meta.json").read_text())["lora_style"]
        self.assertEqual((meta["task"], meta["length"]), ("t2i", 1))
        record = json.loads(Path(meta["annotation"]).read_text())
        self.assertEqual(Path(meta["root"]) / record["image"], src / "cat.png")
        self.assertEqual([turn["value"] for turn in record["conversations"]], ["抱琵琶的猫", "<image>"])


if __name__ == "__main__":
    unittest.main()
