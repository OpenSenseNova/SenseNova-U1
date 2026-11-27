#!/usr/bin/env python3
# Copyright (c) SenseNovaLM contributors. Licensed under Apache-2.0.
"""Validate a trained LoRA checkpoint and both exported adapter formats on CPU.

Run export_lora_to_hf.py with --format both first, then::

    python training/tools/validate_lora_checkpoint.py \
        --checkpoint /path/to/lora_state.pt --export-dir /path/to/export \
        --report /path/to/validation.json

All checkpoint/exported tensors are checked. The real inference loader is
additionally tested on small slices of up to three adapter modules, without
loading the base model. This validates saved updates and export semantics;
it does not establish training convergence or generated image quality.

Pass --previous-checkpoint to additionally verify that resumed training kept
the same adapter keys/configuration, advanced the saved optimizer step, and
changed at least one adapter tensor.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def _load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_tensor(actual: torch.Tensor, expected: torch.Tensor, key: str) -> None:
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(actual, expected):
        raise ValueError(f"Exported tensor differs from checkpoint: {key}")


def _check_keys(actual, expected, artifact: str) -> None:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{artifact} keys mismatch; missing={missing}, extra={extra}")


def _make_linear_module(module_path: str, in_features: int, out_features: int):
    model = torch.nn.Module()
    node = model
    parts = module_path.split(".")
    for name in parts[:-1]:
        child = torch.nn.Module()
        node.add_module(name, child)
        node = child
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(0.25)
    node.add_module(parts[-1], linear)
    return model, linear


def _checkpoint_path(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    return path / "lora_state.pt" if path.is_dir() else path


def _compare_previous_checkpoint(previous_checkpoint: Path, state: dict, config: dict, step: int) -> dict:
    previous_checkpoint = _checkpoint_path(previous_checkpoint)
    previous = torch.load(previous_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(previous, dict) or not isinstance(previous.get("lora_state_dict"), dict):
        raise ValueError("Previous checkpoint must contain a lora_state_dict dictionary.")
    previous_state = previous["lora_state_dict"]
    _check_keys(previous_state, state, "Previous checkpoint LoRA")
    if previous.get("lora_config") != config:
        raise ValueError("Previous checkpoint LoRA config differs from current checkpoint.")
    if previous.get("num_lora_tensors", len(previous_state)) != len(previous_state):
        raise ValueError("Previous checkpoint num_lora_tensors does not match its state dict.")
    # The saver writes TrainState.step_count, a Python int incremented only
    # after successful optimizer updates; do not infer it from directory names.
    previous_step = previous.get("step")
    if isinstance(previous_step, bool) or not isinstance(previous_step, int) or previous_step < 0:
        raise ValueError("Previous checkpoint step must be a nonnegative integer.")
    if step <= previous_step:
        raise ValueError(f"Checkpoint step must strictly increase after resuming: previous={previous_step}, current={step}.")
    changed = 0
    for key, current in state.items():
        old = previous_state[key]
        if not isinstance(old, torch.Tensor) or old.shape != current.shape or old.dtype != current.dtype:
            raise ValueError(f"Previous checkpoint tensor shape/dtype differs: {key}")
        if not bool(torch.isfinite(old).all()):
            raise ValueError(f"Previous checkpoint tensor contains non-finite values: {key}")
        changed += int(not torch.equal(current, old))
    if changed == 0:
        raise ValueError("No LoRA tensors changed after resuming, despite an increased checkpoint step.")
    return {
        "previous_checkpoint": str(previous_checkpoint),
        "previous_step": previous_step,
        "changed_tensor_count": changed,
    }


def validate_checkpoint(
    checkpoint: Path,
    export_dir: Path,
    sample_modules: int = 3,
    sample_size: int = 16,
    previous_checkpoint: Path | None = None,
) -> dict:
    if sample_modules <= 0 or sample_size <= 0:
        raise ValueError("sample_modules and sample_size must be positive integers.")
    checkpoint = _checkpoint_path(checkpoint)
    export_dir = Path(export_dir).expanduser().resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary.")
    state = payload.get("lora_state_dict")
    config = payload.get("lora_config")
    if not isinstance(state, dict) or not state or not isinstance(config, dict):
        raise ValueError("Checkpoint must contain nonempty lora_state_dict and lora_config.")
    rank = config.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("Checkpoint LoRA rank must be a positive integer.")
    alpha = float(config["alpha"])
    if not math.isfinite(alpha):
        raise ValueError("Checkpoint LoRA alpha must be finite.")
    step = payload.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer.")
    if payload.get("num_lora_tensors", len(state)) != len(state):
        raise ValueError("Checkpoint num_lora_tensors does not match its state dict.")

    # Independently derive inference paths from the canonical base-model
    # converter mapping; do not validate the exporter against its own output.
    with Path(__file__).with_name("key_mappings.json").open(encoding="utf-8") as stream:
        mapping = dict(json.load(stream)["neo++_mot"])
    modules = {}
    total_parameters = 0
    for key, tensor in state.items():
        match = re.fullmatch(r"(?:model\.)?language_model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight", key)
        if match is None:
            raise ValueError(f"Unexpected checkpoint key: {key}")
        layer, leaf, side = match.groups()
        if f"{leaf}.weight" not in mapping:
            raise ValueError(f"No inference mapping for checkpoint target: {leaf}")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.is_floating_point():
            raise ValueError(f"Expected a floating-point matrix: {key}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Checkpoint tensor contains non-finite values: {key}")
        hf_module = f"language_model.model.layers.{layer}.{mapping[f'{leaf}.weight'].removesuffix('.weight')}"
        pair = modules.setdefault(hf_module, {})
        if side in pair:
            raise ValueError(f"Duplicate checkpoint target: {hf_module}.lora_{side}")
        pair[side] = tensor
        total_parameters += tensor.numel()

    nonzero_b = []
    for name, pair in modules.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Missing paired A/B tensor: {name}")
        a, b = pair["A"], pair["B"]
        if a.shape[0] != rank or b.shape[1] != rank or min(*a.shape, *b.shape) <= 0:
            raise ValueError(f"A/B shape or rank mismatch for {name}: A={tuple(a.shape)}, B={tuple(b.shape)}, r={rank}")
        if bool(torch.count_nonzero(b)):
            nonzero_b.append(name)
    if not nonzero_b:
        raise ValueError("Every LoRA B tensor is zero; no saved training update was found.")
    comparison = {}
    if previous_checkpoint is not None:
        comparison = _compare_previous_checkpoint(previous_checkpoint, state, config, step)

    peft_path = export_dir / "adapter_model.safetensors"
    native_path = export_dir / "lora.safetensors"
    with (export_dir / "adapter_config.json").open(encoding="utf-8") as stream:
        peft_config = json.load(stream)
    if peft_config.get("r") != rank or peft_config.get("lora_alpha") != alpha:
        raise ValueError("PEFT config rank/alpha differs from checkpoint.")
    if peft_config.get("lora_dropout") != float(config.get("dropout", 0.0)):
        raise ValueError("PEFT config dropout differs from checkpoint.")
    if peft_config.get("peft_type") != "LORA" or peft_config.get("bias") != "none":
        raise ValueError("PEFT config has unsupported adapter type or bias.")
    if peft_config.get("rank_pattern") or peft_config.get("alpha_pattern") or peft_config.get("use_rslora"):
        raise ValueError("PEFT config overrides would change the checkpoint scaling.")
    _check_keys(peft_config.get("target_modules", []), modules, "PEFT target_modules")

    expected_peft = {f"base_model.model.{name}.lora_{side}.weight": value
                     for name, pair in modules.items() for side, value in pair.items()}
    with safe_open(str(peft_path), framework="pt", device="cpu") as exported:
        _check_keys(exported.keys(), expected_peft, "PEFT adapter")
        for key, value in expected_peft.items():
            _check_tensor(exported.get_tensor(key), value, key)

    expected_alpha = torch.tensor(alpha, dtype=torch.float32)
    if not bool(torch.isfinite(expected_alpha)):
        raise ValueError("Checkpoint alpha cannot be represented by native float32 metadata.")
    expected_native = {}
    for name, pair in modules.items():
        prefix = f"diffusion_model.{name}"
        expected_native[f"{prefix}.lora_down.weight"] = pair["A"]
        expected_native[f"{prefix}.lora_up.weight"] = pair["B"]
        expected_native[f"{prefix}.alpha"] = expected_alpha
    with safe_open(str(native_path), framework="pt", device="cpu") as exported:
        _check_keys(exported.keys(), expected_native, "Native adapter")
        for key, value in expected_native.items():
            _check_tensor(exported.get_tensor(key), value, key)

        repo_root = Path(__file__).resolve().parents[2]
        loader = _load_file_module("_validation_native_lora", repo_root / "src/sensenova_u1/utils/lora.py")
        # Prefer modules that changed, then fill remaining slots deterministically.
        selected = (sorted(nonzero_b) + sorted(set(modules) - set(nonzero_b)))[:sample_modules]
        samples = []
        for name in selected:
            pair = modules[name]
            # Favor active rows/columns while retaining the complete LoRA rank.
            columns = pair["A"].float().abs().sum(dim=0).topk(min(sample_size, pair["A"].shape[1])).indices
            rows = pair["B"].float().abs().sum(dim=1).topk(min(sample_size, pair["B"].shape[0])).indices
            a, b = pair["A"][:, columns].float(), pair["B"][rows, :].float()
            prefix = f"diffusion_model.{name}"
            sampled_state = {
                f"{prefix}.lora_down.weight": exported.get_tensor(f"{prefix}.lora_down.weight")[:, columns],
                f"{prefix}.lora_up.weight": exported.get_tensor(f"{prefix}.lora_up.weight")[rows, :],
                f"{prefix}.alpha": exported.get_tensor(f"{prefix}.alpha"),
            }
            model, linear = _make_linear_module(name, a.shape[1], b.shape[0])
            # Nonzero starting weights and non-unit strength check additive
            # merging and preserve alpha/r even when alpha differs from rank.
            strength = 0.5
            expected_delta = (strength * float(expected_alpha) / rank) * (b @ a)
            expected_weight = linear.weight.detach().clone() + expected_delta
            loader.load_and_merge_lora_weight(model, sampled_state, strength=strength)
            if not bool(torch.isfinite(linear.weight).all()):
                raise ValueError(f"Native loader produced non-finite weights: {name}")
            torch.testing.assert_close(linear.weight, expected_weight, rtol=1e-5, atol=1e-6)
            samples.append({
                "module": name,
                "original_a_shape": list(pair["A"].shape),
                "original_b_shape": list(pair["B"].shape),
                "sample_weight_shape": list(linear.weight.shape),
                "strength": strength,
                "max_abs_delta": expected_delta.abs().max().item(),
                "max_abs_error": (linear.weight.detach() - expected_weight).abs().max().item(),
            })

    return {
        "status": "passed", "checkpoint": str(checkpoint), "export_dir": str(export_dir),
        "step": step, "rank": rank, "alpha": alpha, "num_lora_tensors": len(state),
        "num_modules": len(modules), "num_parameters": total_parameters, "nonzero_b_count": len(nonzero_b),
        "all_tensors_finite": True, "peft_export_matches": True, "native_export_matches": True,
        "loader_samples": samples,
        "scope": "CPU checkpoint/export validation and sampled native adapter merge; no full-model inference",
        **comparison,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="lora_state.pt or its parent directory.")
    parser.add_argument("--previous-checkpoint", type=Path, help="Earlier lora_state.pt or parent directory to verify resumed updates.")
    parser.add_argument("--export-dir", required=True, type=Path, help="Existing exporter --format both output.")
    parser.add_argument("--report", type=Path, help="Also write the JSON report here, including failures.")
    parser.add_argument("--sample-modules", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=16, help="Maximum sampled input/output width per module.")
    args = parser.parse_args(argv)
    try:
        report = validate_checkpoint(
            args.checkpoint, args.export_dir, args.sample_modules, args.sample_size,
            previous_checkpoint=args.previous_checkpoint,
        )
    except Exception as exc:
        report = {"status": "failed", "checkpoint": str(args.checkpoint), "export_dir": str(args.export_dir),
                  "error": f"{type(exc).__name__}: {exc}"}
        if args.previous_checkpoint is not None:
            report["previous_checkpoint"] = str(args.previous_checkpoint)
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
