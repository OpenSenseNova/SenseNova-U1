"""Area-budgeted LoRA fine-tuning of sensenova/SenseNova-U1.6-8B-MoT.

U1.5 and U1.6 have the same architecture. This reuses their existing model
implementation and the shared dense-LoRA configuration; the only model option
absent from that shared configuration is the existing convolutional pixel head.
Sampling parameters are read from the frozen checkpoint's published config.
"""

import os

from configs.sensenovavl_qwen3_gen.sensenovau1_8b_mot_sft import *  # noqa: F403
from sensenovavl.utils.model_compatibility import validate_u16_base_config

if not MODEL_NAME_OR_PATH:
    raise ValueError("MODEL_NAME_OR_PATH must identify a local U1.6 checkpoint")
HF_BASE_CONFIG = validate_u16_base_config(MODEL_NAME_OR_PATH)
if not lora_enabled:
    raise ValueError("The U1.6 LoRA configuration requires lora_enabled=true")
if mot_random_init or not freeze_llm or not freeze_backbone:
    raise ValueError("U1.6 LoRA requires frozen, pretrained base weights")
if post_layer_num != 0:
    raise ValueError("U1.6 LoRA requires the published 42-layer backbone")

GEN_IMAGE_SIZE = int(os.environ.get("gen_image_size", 2048))
if GEN_IMAGE_SIZE <= 0 or GEN_IMAGE_SIZE % 32:
    raise ValueError("gen_image_size must be a positive multiple of 32")
RESOLUTION_MODE = os.environ.get("LORA_RESOLUTION_MODE", "native_area")
if RESOLUTION_MODE not in ("native_area", "square_crop"):
    raise ValueError("LORA_RESOLUTION_MODE must be native_area or square_crop")
GEN_MAX_PIXELS = int(os.environ.get("max_pixels_gen", GEN_IMAGE_SIZE**2))
GEN_MIN_PIXELS = int(os.environ.get("min_pixels_gen", int(0.97 * GEN_MAX_PIXELS)))
if not 0 < GEN_MIN_PIXELS <= GEN_MAX_PIXELS:
    raise ValueError("Generation pixel bounds must be positive and ordered")
IMAGE_TOKENS = (GEN_IMAGE_SIZE // 32) ** 2 if RESOLUTION_MODE == "square_crop" else (GEN_MAX_PIXELS + 1023) // 1024
max_sample_tokens = int(os.environ.get("max_sample_tokens", SEQ_LEN))
if min(SEQ_LEN, max_sample_tokens) < IMAGE_TOKENS + 512:
    raise ValueError("Sequence budgets must fit the image plus at least 512 text/template tokens")
if max_sample_tokens > SEQ_LEN:
    raise ValueError("max_sample_tokens cannot exceed seq_len")

strict_pretrained_load = True
model.update(
    {
        name: HF_BASE_CONFIG[name]
        for name in (
            "use_pixel_head",
            "noise_scale_max_value",
            "add_noise_scale_embedding",
            "noise_scale_mode",
            "noise_scale_base_image_seq_len",
            "noise_scale",
            "timestep_shift",
            "time_schedule",
            "time_shift_type",
            "base_shift",
            "max_shift",
            "base_image_seq_len",
            "max_image_seq_len",
            "P_mean",
            "P_std",
            "t_eps",
            "fm_head_dim",
            "fm_head_layers",
            "fm_head_mlp_ratio",
        )
    }
)
averaged_model["enable"] = False
data.update(
    native_image_count_limit=1,
    # Native resolution resizes the complete image, preserving its aspect ratio
    # up to the model's 32-pixel alignment. Square cropping is opt-in only.
    fixed_image_size_gen=(GEN_IMAGE_SIZE, GEN_IMAGE_SIZE) if RESOLUTION_MODE == "square_crop" else None,
    candidate_resolutions_for_gen=[(GEN_IMAGE_SIZE, GEN_IMAGE_SIZE)],
    min_pixels_gen=GEN_IMAGE_SIZE**2 if RESOLUTION_MODE == "square_crop" else GEN_MIN_PIXELS,
    max_pixels_gen=GEN_IMAGE_SIZE**2 if RESOLUTION_MODE == "square_crop" else GEN_MAX_PIXELS,
    max_sample_tokens=max_sample_tokens,
)
CHECKPOINT_EVERY = int(os.environ.get("checkpoint_every", 100))
CHECKPOINT_SNAPSHOT_EVERY = int(os.environ.get("checkpoint_snapshot_every", 1000))
if CHECKPOINT_EVERY < 1 or CHECKPOINT_SNAPSHOT_EVERY < 1:
    raise ValueError("Checkpoint intervals must be positive")
ckpt.update(checkpoint_every=CHECKPOINT_EVERY, oss_snapshot_freq=CHECKPOINT_SNAPSHOT_EVERY)
