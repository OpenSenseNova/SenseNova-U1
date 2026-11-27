import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

TOOLS = Path(__file__).resolve().parents[1] / "training/tools"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = load_tool("validate_lora_checkpoint")
exporter = load_tool("export_lora_to_hf")


class TrainingLoRAValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.checkpoint = self.directory / "lora_state.pt"
        self.export_dir = self.directory / "export"
        self.prefix = "model.language_model.layers.2.attention.wq_mot_gen"
        self.payload = {
            "lora_state_dict": {
                f"{self.prefix}.lora_A.weight": torch.arange(1, 13, dtype=torch.bfloat16).reshape(2, 6),
                f"{self.prefix}.lora_B.weight": torch.arange(1, 11, dtype=torch.bfloat16).reshape(5, 2),
            },
            "lora_config": {"r": 2, "alpha": 6, "dropout": 0.0},
            "step": 3,
            "num_lora_tensors": 2,
        }
        self.write_checkpoint()
        exporter.main(["--src", str(self.checkpoint), "--tgt", str(self.export_dir), "--format", "both"])

    def write_checkpoint(self):
        torch.save(self.payload, self.checkpoint)

    def save_previous_checkpoint(self):
        # The directory label deliberately differs from payload["step"].
        previous = self.directory / "initial" / "999" / "lora_state.pt"
        previous.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.payload, previous)
        return previous

    def test_saved_updates_and_both_exports_match_with_real_loader(self):
        report = validator.validate_checkpoint(self.directory, self.export_dir, sample_size=3)

        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["step"], 3)
        self.assertEqual(report["num_lora_tensors"], 2)
        self.assertEqual(report["num_modules"], 1)
        self.assertEqual(report["nonzero_b_count"], 1)
        self.assertEqual(report["num_parameters"], 22)
        self.assertTrue(report["peft_export_matches"])
        self.assertTrue(report["native_export_matches"])
        sample = report["loader_samples"][0]
        self.assertEqual(sample["module"], "language_model.model.layers.2.self_attn.q_proj_mot_gen")
        self.assertEqual(sample["sample_weight_shape"], [3, 3])
        self.assertGreater(sample["max_abs_delta"], 0)
        self.assertEqual(sample["max_abs_error"], 0)

    def test_untrained_and_nonfinite_checkpoints_fail(self):
        for invalid_value, error in ((0.0, "Every LoRA B tensor is zero"), (float("nan"), "non-finite")):
            with self.subTest(invalid_value=invalid_value):
                self.payload["lora_state_dict"][f"{self.prefix}.lora_B.weight"].fill_(invalid_value)
                self.write_checkpoint()

                with self.assertRaisesRegex(ValueError, error):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir)

    def test_missing_pairs_and_invalid_rank_are_rejected(self):
        b = self.payload["lora_state_dict"].pop(f"{self.prefix}.lora_B.weight")
        self.payload["num_lora_tensors"] = 1
        self.write_checkpoint()
        with self.assertRaisesRegex(ValueError, "Missing paired A/B"):
            validator.validate_checkpoint(self.checkpoint, self.export_dir)

        self.payload["lora_state_dict"][f"{self.prefix}.lora_B.weight"] = b[:, :1]
        self.payload["num_lora_tensors"] = 2
        self.write_checkpoint()
        with self.assertRaisesRegex(ValueError, "shape or rank mismatch"):
            validator.validate_checkpoint(self.checkpoint, self.export_dir)

    def test_changed_exported_weights_and_native_alpha_are_rejected(self):
        for filename in ("adapter_model.safetensors", "lora.safetensors"):
            path = self.export_dir / filename
            original = load_file(str(path))
            keys = [key for key in original if key.endswith("weight")][:1]
            if filename == "lora.safetensors":
                keys.append(next(key for key in original if key.endswith(".alpha")))
            for key in keys:
                with self.subTest(filename=filename, key=key):
                    changed = {name: value.clone() for name, value in original.items()}
                    changed[key] += 1
                    save_file(changed, str(path))
                    with self.assertRaisesRegex(ValueError, "Exported tensor differs"):
                        validator.validate_checkpoint(self.checkpoint, self.export_dir)
                    save_file(original, str(path))

    def test_wrong_exported_paths_are_rejected(self):
        path = self.export_dir / "lora.safetensors"
        state = load_file(str(path))
        key = next(key for key in state if key.endswith("lora_down.weight"))
        state[key.replace("self_attn.q_proj_mot_gen", "attention.wq_mot_gen")] = state.pop(key)
        save_file(state, str(path))

        with self.assertRaisesRegex(ValueError, "Native adapter keys mismatch"):
            validator.validate_checkpoint(self.checkpoint, self.export_dir)

    def test_peft_config_alpha_and_targets_must_match(self):
        path = self.export_dir / "adapter_config.json"
        original = json.loads(path.read_text())
        for key, value, error in (
            ("lora_alpha", 1, "rank/alpha differs"),
            ("target_modules", ["attention.wq_mot_gen"], "target_modules keys mismatch"),
        ):
            with self.subTest(key=key):
                changed = {**original, key: value}
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, error):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir)

    def test_cli_writes_json_for_success_and_failure(self):
        report_path = self.directory / "reports/checkpoint.json"
        args = [
            "--checkpoint",
            str(self.checkpoint),
            "--export-dir",
            str(self.export_dir),
            "--report",
            str(report_path),
        ]
        with redirect_stdout(StringIO()) as stdout:
            code = validator.main(args)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), json.loads(report_path.read_text()))
        self.assertEqual(json.loads(report_path.read_text())["status"], "passed")

        self.payload["lora_state_dict"][f"{self.prefix}.lora_B.weight"].zero_()
        self.write_checkpoint()
        with redirect_stdout(StringIO()):
            code = validator.main(args)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(report_path.read_text())["status"], "failed")
        self.assertIn("Every LoRA B tensor is zero", json.loads(report_path.read_text())["error"])

    def test_cli_compares_resumed_updates_using_saved_step_and_tensor_values(self):
        previous = self.save_previous_checkpoint()
        self.payload["step"] = 4
        self.payload["lora_state_dict"][f"{self.prefix}.lora_B.weight"][-1, -1] += 1
        self.write_checkpoint()
        exporter.main(["--src", str(self.checkpoint), "--tgt", str(self.export_dir), "--format", "both"])
        report_path = self.directory / "resumed.json"

        with redirect_stdout(StringIO()):
            code = validator.main(
                [
                    "--checkpoint",
                    str(self.checkpoint),
                    "--export-dir",
                    str(self.export_dir),
                    "--previous-checkpoint",
                    str(previous.parent),
                    "--report",
                    str(report_path),
                ]
            )

        self.assertEqual(code, 0)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["previous_checkpoint"], str(previous))
        self.assertEqual(report["previous_step"], 3)
        self.assertEqual(report["step"], 4)
        self.assertEqual(report["changed_tensor_count"], 1)

    def test_increased_step_without_changed_tensors_is_rejected(self):
        previous = self.save_previous_checkpoint()
        self.payload["step"] = 4
        self.write_checkpoint()

        with self.assertRaisesRegex(ValueError, "No LoRA tensors changed"):
            validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)

    def test_resumed_step_must_strictly_increase(self):
        previous = self.save_previous_checkpoint()
        self.payload["lora_state_dict"][f"{self.prefix}.lora_B.weight"][-1, -1] += 1
        for step in (2, 3):
            with self.subTest(step=step):
                self.payload["step"] = step
                self.write_checkpoint()

                with self.assertRaisesRegex(ValueError, "step must strictly increase"):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)

    def test_previous_keys_and_complete_config_must_match(self):
        previous = self.save_previous_checkpoint()
        original = deepcopy(self.payload)
        self.payload["step"] = 4
        self.write_checkpoint()
        old = deepcopy(original)
        old["lora_state_dict"].pop(f"{self.prefix}.lora_B.weight")
        torch.save(old, previous)
        with self.assertRaisesRegex(ValueError, "Previous checkpoint LoRA keys mismatch"):
            validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)

        for changed_config in ({"alpha": 12}, {"target_prefixes": ["other"]}):
            with self.subTest(changed_config=changed_config):
                old = deepcopy(original)
                old["lora_config"].update(changed_config)
                torch.save(old, previous)
                with self.assertRaisesRegex(ValueError, "LoRA config differs"):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)

    def test_invalid_previous_tensor_and_step_are_rejected(self):
        previous = self.save_previous_checkpoint()
        original = deepcopy(self.payload)
        self.payload["step"] = 4
        self.write_checkpoint()
        for invalid_step in ("3", True):
            with self.subTest(invalid_step=invalid_step):
                torch.save({**original, "step": invalid_step}, previous)
                with self.assertRaisesRegex(ValueError, "Previous checkpoint step must be"):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)

        for kind, error in (("shape", "shape/dtype differs"), ("nan", "non-finite")):
            with self.subTest(kind=kind):
                old = deepcopy(original)
                key = f"{self.prefix}.lora_B.weight"
                if kind == "shape":
                    old["lora_state_dict"][key] = old["lora_state_dict"][key][:1]
                else:
                    old["lora_state_dict"][key][0, 0] = float("nan")
                torch.save(old, previous)
                with self.assertRaisesRegex(ValueError, error):
                    validator.validate_checkpoint(self.checkpoint, self.export_dir, previous_checkpoint=previous)


if __name__ == "__main__":
    unittest.main()
