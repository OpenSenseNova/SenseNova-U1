#!/usr/bin/env python3
# Copyright (c) SenseNova contributors. Licensed under Apache-2.0.
"""Export lora_state.pt for the T2I inference CLI or PEFT."""

import argparse
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

# Use the full checkpoint converter's mapping, limited to dense generation projections.
KEY = re.compile(
    r"(?:model\.)?language_model\.layers\.(\d+)\."
    r"(attention\.w[qkvo]_mot_gen|feed_forward_mot_gen\.w[123])\.lora_([AB])\.weight"
)


def _adapter_pairs(state, rank):
    """Group the two matrices by their full HF target path, checking before any write."""
    if not isinstance(state, dict) or not state:
        raise ValueError("LoRA state dict must contain at least one adapter pair.")
    with Path(__file__).with_name("key_mappings.json").open(encoding="utf-8") as handle:
        mapping = dict(json.load(handle)["neo++_mot"])

    pairs = {}
    for key, tensor in state.items():
        match = KEY.fullmatch(key)
        if not match:
            raise ValueError(f"Unsupported LoRA target or unexpected key {key!r}.")
        layer, projection, side = match.groups()
        mapped = mapping[f"{projection}.weight"].rsplit(".", 1)[0]
        module = f"language_model.model.layers.{layer}.{mapped}"
        pair = pairs.setdefault(module, {})
        if side in pair:
            raise ValueError(f"Multiple checkpoint keys map to {module}.lora_{side}.weight.")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.is_floating_point():
            raise ValueError(f"Expected a floating-point matrix for {key!r}.")
        if min(tensor.shape) <= 0 or tensor.shape[0 if side == "A" else 1] != rank:
            raise ValueError(f"LoRA rank/shape mismatch for {key!r}, r={rank}, shape={tuple(tensor.shape)}.")
        pair[side] = tensor.clone(memory_format=torch.contiguous_format)
    for module, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f"LoRA target {module!r} is missing its paired A/B tensor.")
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path, help="Training checkpoint lora_state.pt")
    parser.add_argument("--tgt", required=True, type=Path, help="Output directory")
    parser.add_argument("--format", choices=("native", "peft", "both"), default="native")
    parser.add_argument("--base_model_name_or_path", help="Optional PEFT base model metadata")
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.src.expanduser(), map_location="cpu", weights_only=True)
    config = checkpoint.get("lora_config")
    if not isinstance(config, dict) or "r" not in config or "alpha" not in config:
        raise ValueError("LoRA checkpoint must include lora_config.r and lora_config.alpha.")
    rank = config["r"]
    alpha = float(config["alpha"])
    dropout = float(config.get("dropout", 0.0))
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA alpha must be finite and positive.")
    if not 0 <= dropout < 1:
        raise ValueError("LoRA dropout must be in [0, 1).")

    pairs = _adapter_pairs(checkpoint.get("lora_state_dict"), rank)
    if "num_lora_tensors" in checkpoint and checkpoint["num_lora_tensors"] != 2 * len(pairs):
        raise ValueError("LoRA tensor count does not match checkpoint metadata.")
    output = args.tgt.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    if args.format in ("native", "both"):
        native = {}
        for module, pair in pairs.items():
            prefix = f"diffusion_model.{module}"
            native[f"{prefix}.lora_down.weight"] = pair["A"]
            native[f"{prefix}.lora_up.weight"] = pair["B"]
            native[f"{prefix}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        save_file(native, str(output / "lora.safetensors"))

    if args.format in ("peft", "both"):
        peft = {
            f"base_model.model.{module}.lora_{side}.weight": tensor
            for module, pair in pairs.items()
            for side, tensor in pair.items()
        }
        save_file(peft, str(output / "adapter_model.safetensors"))
        adapter = {
            "peft_type": "LORA",
            "base_model_name_or_path": args.base_model_name_or_path,
            "inference_mode": True,
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "target_modules": sorted(pairs),
        }
        (output / "adapter_config.json").write_text(json.dumps(adapter, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(pairs)} LoRA targets to {output}")


if __name__ == "__main__":
    main()
