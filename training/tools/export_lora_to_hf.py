#!/usr/bin/env python3
# Copyright (c) SenseNovaLM contributors. Licensed under Apache-2.0.
"""Convert an internevo LoRA checkpoint into a PEFT or native inference adapter.

The training-side saver (``sensenovalm/checkpoint/checkpoint_manager.py``)
writes a ``lora_state.pt`` file containing::

    {
        "lora_state_dict": {"<module>.lora_A.weight": Tensor, ...},
        "lora_config":     {"r": ..., "alpha": ..., "dropout": ...,
                             "target_prefixes": [...], "target_leaf_names": [...]},
        "step":            int,
        "num_lora_tensors": int,
    }

This script reads that file and emits a PEFT-style adapter directory::

    <output_dir>/
        adapter_model.safetensors    # weight tensors with PEFT key naming
        adapter_config.json          # rank/alpha/target_modules/etc.

loadable on the full HF NEOChatModel with::

    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model, "<output_dir>")

Use ``--format native`` to write ``lora.safetensors`` for
``python examples/t2i/inference.py --lora_path <output_dir>/lora.safetensors``.
Use ``--format both`` to emit both formats.
Native adapters use the inference loader's ``lora_down``/``lora_up`` names
and include each module's alpha so its effective scale remains alpha / r.

Only the generation attention and dense FFN targets implemented by the
training LoRA defaults are supported. Other targets fail explicitly rather
than producing an adapter whose names cannot match the inference model.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Dict, List

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("export_lora_to_hf")

# Share the base checkpoint converter's verified mapping. Restrict the scope
# to the generation targets supported by the training LoRA implementation.
_SUPPORTED_MODULES = (
    "attention.wq_mot_gen",
    "attention.wk_mot_gen",
    "attention.wv_mot_gen",
    "attention.wo_mot_gen",
    "feed_forward_mot_gen.w1",
    "feed_forward_mot_gen.w2",
    "feed_forward_mot_gen.w3",
)
with Path(__file__).with_name("key_mappings.json").open(encoding="utf-8") as _f:
    _weight_mapping = dict(json.load(_f)["neo++_mot"])
_MODULE_MAPPING = {
    name: _weight_mapping[f"{name}.weight"].removesuffix(".weight")
    for name in _SUPPORTED_MODULES
}
_MODULE_RE = re.compile(r"(?:model\.)?language_model\.layers\.(\d+)\.(.+)")
_LORA_KEY_RE = re.compile(r"(.+)\.lora_([AB])\.weight")


def _load_lora_payload(ckpt_path: Path) -> dict:
    if not ckpt_path.exists():
        raise SystemExit(f"LoRA checkpoint not found: {ckpt_path}")
    logger.info(f"Loading LoRA payload from {ckpt_path} ...")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "lora_state_dict" not in payload:
        raise SystemExit(
            f"{ckpt_path} does not look like a LoRA checkpoint (missing 'lora_state_dict')."
        )
    return payload


def _remap_to_hf(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map training modules to the complete HF NEOChatModel module paths."""
    if not isinstance(state, dict) or not state:
        raise ValueError("LoRA state dict must contain at least one adapter pair.")
    out: Dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        match = _LORA_KEY_RE.fullmatch(key)
        if match is None:
            raise ValueError(f"Unexpected key in LoRA state: {key!r}")
        module, side = match.groups()
        module_match = _MODULE_RE.fullmatch(module)
        if module_match is None or module_match[2] not in _MODULE_MAPPING:
            raise ValueError(
                f"Unsupported LoRA target {module!r}; only generation attention "
                "and dense FFN targets under language_model.layers are supported."
            )
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.is_floating_point():
            raise ValueError(f"Expected a floating-point matrix for {key!r}.")
        layer, leaf = module_match.groups()
        hf_key = f"language_model.model.layers.{layer}.{_MODULE_MAPPING[leaf]}.lora_{side}.weight"
        if hf_key in out:
            raise ValueError(f"Multiple checkpoint keys map to {hf_key!r}.")
        out[hf_key] = tensor.contiguous()
    return out


def _remap_to_peft(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rewrite training names into PEFT's full HF model paths.

    PEFT checkpoints store keys *without* the adapter name —
    ``set_peft_model_state_dict`` re-inserts ``.default.`` at load time.
    """
    return {f"base_model.model.{key}": tensor for key, tensor in _remap_to_hf(state).items()}


def _derive_target_modules(state: Dict[str, torch.Tensor]) -> List[str]:
    """Full module paths that received LoRA.

    Full paths (rather than leaf attribute names) keep PEFT's suffix matching
    specific to the layers and branches actually present in the checkpoint.
    """
    return sorted({key.rsplit(".lora_", 1)[0] for key in _remap_to_hf(state)})


def _validate_lora_config(state: Dict[str, torch.Tensor], config: dict) -> dict:
    """Reject incomplete pairs or metadata that would change the trained delta."""
    if not isinstance(config, dict) or "r" not in config or "alpha" not in config:
        raise ValueError("LoRA checkpoint must include lora_config.r and lora_config.alpha.")
    rank = config["r"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"LoRA rank must be a positive integer, got {rank!r}.")
    alpha = float(config["alpha"])
    dropout = float(config.get("dropout", 0.0))
    if not math.isfinite(alpha):
        raise ValueError("LoRA alpha must be finite.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("LoRA dropout must be in [0, 1).")
    for module in sorted({key.rsplit(".lora_", 1)[0] for key in state}):
        a_key, b_key = f"{module}.lora_A.weight", f"{module}.lora_B.weight"
        if a_key not in state or b_key not in state:
            raise ValueError(f"LoRA target {module!r} is missing its paired A/B tensor.")
        a, b = state[a_key], state[b_key]
        if a.shape[0] != rank or b.shape[1] != rank or min(*a.shape, *b.shape) <= 0:
            raise ValueError(
                f"LoRA rank/shape mismatch for {module!r}: r={rank}, "
                f"A={tuple(a.shape)}, B={tuple(b.shape)}."
            )
    return {"r": rank, "alpha": alpha, "dropout": dropout}


def _remap_to_native(state: Dict[str, torch.Tensor], alpha: float) -> Dict[str, torch.Tensor]:
    """Convert HF paths to the format used by utils/lora.py and --lora_path."""
    out: Dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        module, side = key.rsplit(".lora_", 1)
        native_module = f"diffusion_model.{module}"
        native_side = "down" if side == "A.weight" else "up"
        out[f"{native_module}.lora_{native_side}.weight"] = tensor
        out[f"{native_module}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
    return out


def _write_adapter_config(
    output_dir: Path,
    lora_config: dict,
    target_modules: List[str],
    base_model_name_or_path: str,
) -> Path:
    cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": None,
        "layers_to_transform": None,
        "lora_alpha": lora_config["alpha"],
        "lora_dropout": lora_config["dropout"],
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": lora_config["r"],
        "rank_pattern": {},
        "revision": None,
        "target_modules": target_modules,
        "task_type": None,
    }
    path = output_dir / "adapter_config.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return path


def _save_safetensors(state: Dict[str, torch.Tensor], out_path: Path) -> Path:
    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise SystemExit(
            "safetensors is required for export. Install with: pip install safetensors"
        ) from e
    # safetensors disallows shared storage — clone every tensor defensively.
    state = {k: v.detach().clone().contiguous() for k, v in state.items()}
    save_file(state, str(out_path))
    return out_path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="Path to the lora_state.pt produced by training.")
    p.add_argument("--tgt", required=True, help="Output directory for the exported adapter.")
    p.add_argument(
        "--format", choices=("peft", "native", "both"), default="peft",
        help="peft: PeftModel adapter; native: lora.safetensors for examples/t2i --lora_path; both: emit both.",
    )
    p.add_argument(
        "--base_model_name_or_path",
        default="SenseNova/SenseNova-U1-8B-MoT-SFT",
        help="String stored in adapter_config.base_model_name_or_path. "
             "Only used as metadata — the LoRA still has to be loaded onto whatever model you initialize.",
    )
    args = p.parse_args(argv)

    src = Path(args.src).expanduser().resolve()
    tgt = Path(args.tgt).expanduser().resolve()
    payload = _load_lora_payload(src)
    raw_state = payload["lora_state_dict"]
    hf_state = _remap_to_hf(raw_state)
    lora_config = _validate_lora_config(hf_state, payload.get("lora_config", {}))
    target_modules = _derive_target_modules(raw_state)
    logger.info(f"Detected {len(target_modules)} target modules: {target_modules}")
    tgt.mkdir(parents=True, exist_ok=True)
    if args.format in ("peft", "both"):
        peft_state = _remap_to_peft(raw_state)
        safetensors_path = _save_safetensors(peft_state, tgt / "adapter_model.safetensors")
        config_path = _write_adapter_config(tgt, lora_config, target_modules, args.base_model_name_or_path)
        logger.info(f"Wrote PEFT adapter weights to {safetensors_path}")
        logger.info(f"Wrote PEFT adapter config  to {config_path}")
        logger.info(f"Load with PeftModel.from_pretrained(base_model, '{tgt}')")
    if args.format in ("native", "both"):
        native_state = _remap_to_native(hf_state, lora_config["alpha"])
        native_path = _save_safetensors(native_state, tgt / "lora.safetensors")
        logger.info(f"Wrote native adapter to {native_path}")
        logger.info(f"Pass --lora_path {native_path} to examples/t2i/inference.py")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        logger.error(str(e))
        sys.exit(1)
