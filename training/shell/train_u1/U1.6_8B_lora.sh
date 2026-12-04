#!/bin/bash
# U1.6 8B style LoRA: frozen pixel-head base, about 2048² pixels with native aspect ratios.
# Required: MODEL_NAME_OR_PATH and mm_data_path. All paths may be absolute.
# Train into a writable job directory with TRAIN_WORK_DIR=/path/to/run.
set -euo pipefail
TRAINING_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${TRAIN_WORK_DIR:-${TRAINING_DIR}}"
PYTHON_BIN="${PYTHON_BIN:-${TRAINING_DIR}/.venv/bin/python}"

: "${MODEL_NAME_OR_PATH:?Set the local SenseNova-U1.6-8B-MoT checkpoint directory}"
: "${mm_data_path:?Set the prepared training metadata JSON}"
export MODEL_NAME_OR_PATH mm_data_path
export VOCAB_FILE="${VOCAB_FILE:-${MODEL_NAME_OR_PATH}}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_NAME_OR_PATH}}"
export CONFIG_NAME="${TRAINING_DIR}/configs/sensenovavl_qwen3_gen/sensenovau1_6_8b_mot_lora.py"
export load_optimizer="${load_optimizer:-model}"

export NPROC_PER_NODE="${NPROC_PER_NODE:-8}" NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29500}"
export zero1_size="${zero1_size:--1}" wp_size="${wp_size:-${NPROC_PER_NODE}}"
export tp_size="${tp_size:-1}" pp_size="${pp_size:-1}"

export SEED="${SEED:-42}" lr="${lr:-1e-4}" lr_scheduler_type="${lr_scheduler_type:-constant_with_warmup}"
export min_lr_ratio="${min_lr_ratio:-1.0}" mlp_lr_scale=1.0 weight_decay="${weight_decay:-0}"
export grad_accm="${grad_accm:-1}" total_steps="${total_steps:-1000}" init_steps="${init_steps:-20}"
export checkpoint_every="${checkpoint_every:-100}" checkpoint_snapshot_every="${checkpoint_snapshot_every:-1000}"

# A 2K image occupies 4096 image tokens. One image per packed sequence leaves
# room for captions and template tokens without exceeding the 8192-token budget.
export num_imgs="${num_imgs:-1}" seq_len="${seq_len:-8192}" max_sample_tokens="${max_sample_tokens:-8192}"
export num_workers="${num_workers:-2}" dataset_replacement=true
export min_num_frame=1 max_num_frame=1 dynamic_image_version=native_resolution
export CONV_STYLE=sensenovalm2-chat-v3 down_sample_ratio=0.5
export gen_image_size="${gen_image_size:-2048}"
if [[ "${LORA_RESOLUTION_MODE-native_area}" != native_area ]]; then
    printf '%s\n' 'LORA_RESOLUTION_MODE only supports native_area; square_crop has been removed' >&2
    exit 2
fi
export max_pixels=$((gen_image_size * gen_image_size)) min_pixels=$((256 * 256))
export max_pixels_gen="${max_pixels_gen:-$((gen_image_size * gen_image_size))}"
export min_pixels_gen="${min_pixels_gen:-$((max_pixels_gen * 97 / 100))}"
export LLM_DATA_WEIGHTS=0 MM_CC_DATA_WEIGHTS=0

export mot_random_init=false freeze_llm=true freeze_backbone=true freeze_mlp=true unfreeze_mot_gen=false
export lora_enabled=true lora_r="${lora_r:-32}" lora_alpha="${lora_alpha:-32}" lora_dropout="${lora_dropout:-0.0}"
export lora_target="${lora_target:-gen_attn_ffn}" lora_target_prefixes=language_model.layers.

# These match the published U1.6 config.json, including the convolutional head.
export time_schedule=standard time_shift_type=exponential time_base_dist=logit_normal
export base_shift=0.5 max_shift=1.15 base_image_seq_len=64 max_image_seq_len=4096
export noise_scale_mode=resolution noise_scale_base_image_seq_len=64 add_noise_scale_embedding=true
export noise_scale_max_value=16 use_pixel_head=true P_mean=-0.8 P_std=0.8
export cfg_txt_uncond_drop_prob="${cfg_txt_uncond_drop_prob:-0.1}" cfg_img_uncond_drop_prob=0
export cfg_txtimg_uncond_drop_prob="${cfg_txtimg_uncond_drop_prob:-0.1}" cfg_is_uncond_drop_independent=false
export thinking_method=tag pad_dummy_image_gen=false ce_loss_weight=0 enable_und_loss=false
export JOB_NAME="${JOB_NAME:-sensenovau1_6_8b_lora_2k}"
export PYTHONPATH="${TRAINING_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NPROC_PER_NODE}" --nnodes="${NNODES}" --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
    "${TRAINING_DIR}/train_sensenovau1.py" --config "${CONFIG_NAME}" \
    --launcher torch --seed "${SEED}" --backend nccl
