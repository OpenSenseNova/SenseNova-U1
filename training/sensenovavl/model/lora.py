# Copyright (c) SenseNova contributors. Licensed under Apache-2.0.
"""Replicated LoRA adapters for the dense MoT generation projections."""
import math
from contextlib import contextmanager

import torch
from torch import nn


def _full_features(base):
    # ISP gathers the base weight in forward. Each replica needs the full sizes.
    if type(base) is nn.Linear:
        return base.in_features, base.out_features

    from sensenovalm.core.context import global_context as gpc
    from sensenovalm.core.parallel.shard import get_tensor_split_parallel_mode
    from sensenovalm.model.modules.linear import ColumnParallelLinear, RowParallelLinear
    from sensenovalm.utils.parallel import is_using_isp

    size = gpc.get_world_size(get_tensor_split_parallel_mode())
    if size == 1:
        return base.in_features, base.out_features
    if not is_using_isp():
        raise ValueError("Replicated LoRA requires ISP or tp_size=1")
    if isinstance(base, ColumnParallelLinear):
        return base.in_features, base.out_features * size
    if isinstance(base, RowParallelLinear):
        return base.in_features * size, base.out_features
    raise TypeError(f"Unsupported parallel projection: {type(base).__name__}")


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)
        inputs, outputs = _full_features(base)
        opts = dict(bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.lora_A = nn.Linear(inputs, r, **opts)
        self.lora_B = nn.Linear(r, outputs, **opts)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x, *args, **kwargs):
        y = self.base(x, *args, **kwargs)
        delta = self.lora_B(self.lora_A(self.dropout(x))) * self.scale
        if isinstance(y, tuple):
            return (y[0] + delta, *y[1:])
        return y + delta


def inject_lora(model, r=32, alpha=32, dropout=0.0, target="gen_attn_ffn"):
    """Freeze the base and adapt only projections supported by the exporter."""
    if r <= 0 or not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("LoRA requires positive rank and alpha, and dropout in [0, 1)")
    projections = {f"attention.w{q}_mot_gen" for q in "qkvo"}
    if target == "gen_attn_ffn":
        projections.update(f"feed_forward_mot_gen.w{i}" for i in (1, 2, 3))
    elif target != "gen_attn":
        raise ValueError(f"Unknown LoRA target: {target!r}")

    layers = dict(model.named_modules()).get("language_model.layers")
    if layers is None:
        raise ValueError("LoRA requires language_model.layers")
    wrapped = []
    model.requires_grad_(False)
    for index, layer in layers.named_children():
        for path, module in list(layer.named_modules()):
            if path in projections and isinstance(module, nn.Linear):
                parent, leaf = path.split(".")
                setattr(layer.get_submodule(parent), leaf, LoRALinear(module, r, alpha, dropout))
                wrapped.append(f"language_model.layers.{index}.{path}")
    if not wrapped:
        raise ValueError(f"No generation projections matched {target!r}")
    return wrapped


def lora_state_dict(model):
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if ".lora_A." in name or ".lora_B." in name
    }


def load_lora_state_dict(model, state):
    expected = {k for k, _ in model.named_parameters() if ".lora_A." in k or ".lora_B." in k}
    if expected != state.keys():
        raise RuntimeError(f"LoRA checkpoint keys differ: {sorted(expected ^ state.keys())[:8]}")
    model.load_state_dict(state, strict=False)


@contextmanager
def require_lora_base_weights(model):
    """Map full-checkpoint keys onto wrapped layers only during base restoration."""
    def remap(module, state, prefix, *args):
        for key in module.base.state_dict():
            source, dest = prefix + key, prefix + "base." + key
            if (source in state) == (dest in state):
                raise RuntimeError(f"Missing or ambiguous LoRA base weight: {source}")
            if source in state:
                state[dest] = state.pop(source)

    hooks = [m.register_load_state_dict_pre_hook(remap) for m in model.modules() if isinstance(m, LoRALinear)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
