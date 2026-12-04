"""Fail early when a fine-tuning configuration does not match its frozen base."""

import json
from pathlib import Path


def validate_u16_base_config(model_path):
    """Check the shared U1.5/U1.6 8B architecture before constructing the model.

    The normal training loader supports partial initialization for pre-training.
    A frozen-base LoRA run must instead load the complete matching checkpoint.
    Weight completeness is checked separately by ``strict_pretrained_load``.
    """
    path = Path(model_path) / "config.json"
    with path.open() as handle:
        config = json.load(handle)
    expected = {
        "model_type": "neo_chat",
        "downsample_ratio": 0.5,
        "patch_size": 16,
        "use_pixel_head": True,
        "noise_scale_max_value": 16.0,
        "add_noise_scale_embedding": True,
        "noise_scale_mode": "resolution",
        "noise_scale_base_image_seq_len": 64,
        "noise_scale": 1.0,
        "timestep_shift": 1.0,
        "time_schedule": "standard",
        "time_shift_type": "exponential",
        "base_shift": 0.5,
        "max_shift": 1.15,
        "base_image_seq_len": 64,
        "max_image_seq_len": 4096,
        "P_mean": -0.8,
        "P_std": 0.8,
        "t_eps": 0.05,
        "fm_head_dim": 1536,
        "fm_head_layers": 2,
        "fm_head_mlp_ratio": 1,
        "extra_num_layers_post": 0,
        "concat_time_token_num": 0,
        "use_adaLN": False,
        "llm_config.model_type": "qwen3",
        "llm_config.hidden_size": 4096,
        "llm_config.intermediate_size": 12288,
        "llm_config.num_hidden_layers": 42,
        "llm_config.num_attention_heads": 32,
        "llm_config.num_key_value_heads": 8,
        "llm_config.head_dim": 128,
        "llm_config.vocab_size": 151936,
        "llm_config.max_position_embeddings": 262144,
        "llm_config.max_position_embeddings_hw": 10000,
        "llm_config.rope_theta": 5000000.0,
        "llm_config.rope_theta_hw": 10000.0,
        "llm_config.rms_norm_eps": 1e-6,
        "llm_config.attention_bias": False,
        "llm_config.use_sliding_window": False,
        "vision_config.hidden_size": 1024,
        "vision_config.llm_hidden_size": 4096,
        "vision_config.patch_size": 16,
        "vision_config.downsample_ratio": 0.5,
        "vision_config.num_channels": 3,
    }
    differences = []
    for key, value in expected.items():
        actual = config
        for segment in key.split("."):
            actual = actual.get(segment) if isinstance(actual, dict) else None
        if actual != value:
            differences.append(f"{key}: expected {value!r}, found {actual!r}")
    if differences:
        raise ValueError(f"Incompatible U1.6 frozen base {path}: " + "; ".join(differences))
    return config
