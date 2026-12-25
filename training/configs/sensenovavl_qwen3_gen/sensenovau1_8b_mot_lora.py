"""Dense U1 T2I LoRA. Inherit the training topology and read generation settings from the base."""
import os

from configs.sensenovavl_qwen3_gen.sensenovau1_5_8b_mot_pt import *  # noqa: F403
from sensenovavl.utils.model_compatibility import lora_base_settings

if not MODEL_NAME_OR_PATH or any((LLM_PATH, VIT_PATH, MLP_PATH)):
    raise ValueError("Provide one complete local base via MODEL_NAME_OR_PATH")
if mot_random_init or not (freeze_llm and freeze_backbone and freeze_mlp) or post_layer_num or pp_size != 1:
    raise ValueError("LoRA requires a frozen pretrained 8B model and pp_size=1")
if os.environ.get("VAL_DATA_META"):
    raise ValueError("This fixed-step launcher does not support VAL_DATA_META")
if os.environ.get("LORA_RESOLUTION_MODE", "native_area") != "native_area":
    raise ValueError("Only native-aspect-ratio training is supported")

strict_pretrained_load = True
model.update(lora_base_settings(MODEL_NAME_OR_PATH))
averaged_model["enable"] = False
lora = dict(
    r=int(os.environ.get("lora_r", 32)),
    alpha=int(os.environ.get("lora_alpha", 32)),
    dropout=float(os.environ.get("lora_dropout", 0.0)),
    target=os.environ.get("lora_target", "gen_attn_ffn"),
)

# Pack a single full image, retaining room for the caption and template.
size = int(os.environ.get("gen_image_size", 2048))
max_sample_tokens = int(os.environ.get("max_sample_tokens", SEQ_LEN))
if size <= 0 or size % 32 or not 0 < min_pixels_gen <= max_pixels_gen:
    raise ValueError("Use a positive multiple of 32 for gen_image_size and ordered pixel bounds")
if not (max_pixels_gen + 1023) // 1024 + 512 <= max_sample_tokens <= SEQ_LEN:
    raise ValueError("The sequence budget must fit the image and 512 caption/template tokens")
data.update(
    native_image_count_limit=1,
    candidate_resolutions_for_gen=[(size, size)],
    max_sample_tokens=max_sample_tokens,
    num_workers=int(os.environ.get("num_workers", 0)),
)
ckpt.update(
    checkpoint_every=int(os.environ.get("checkpoint_every", 100)),
    oss_snapshot_freq=int(os.environ.get("checkpoint_snapshot_every", 1000)),
)
if min(ckpt["checkpoint_every"], ckpt["oss_snapshot_freq"], total_steps) < 1:
    raise ValueError("Training and checkpoint intervals must be positive")
