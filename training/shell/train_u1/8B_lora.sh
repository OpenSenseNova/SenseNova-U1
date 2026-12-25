#!/usr/bin/env bash
# From training/: bash shell/train_u1/8B_lora.sh /path/to/model /path/to/captioned_images
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
python="${PYTHON_BIN:-$here/.venv/bin/python}"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_NAME_OR_PATH="${1:-${MODEL_NAME_OR_PATH:-}}"
: "${MODEL_NAME_OR_PATH:?Provide the local base model directory}"
export VOCAB_FILE="${VOCAB_FILE:-$MODEL_NAME_OR_PATH}" TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_NAME_OR_PATH}"
export JOB_NAME="${JOB_NAME:-u1_lora}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
cd "${TRAIN_WORK_DIR:-$here}"
export total_steps="${total_steps:-100}"
run="RUN/$JOB_NAME"
if [[ -e "$run/$total_steps/lora_state.pt" ]]; then
    echo "Checkpoint already exists. Set a new JOB_NAME or increase total_steps to resume." >&2
    exit 1
fi
if [[ -n "${2:-}" ]]; then
    # Each loader shard must see data even for sets smaller than the GPU count.
    "$python" "$here/tools/prepare_lora_dataset.py" --image_dir "$2" --output_dir "$run/data" \
        --repeat_time "$NPROC_PER_NODE" --trigger_word "${trigger_word:-}"
    export mm_data_path="$run/data/lora_style_meta.json"
fi
: "${mm_data_path:?Provide a captioned image folder or set mm_data_path to prepared metadata}"

export wp_size="${wp_size:-$NPROC_PER_NODE}" zero1_size=-1 tp_size=1 pp_size=1
export lr="${lr:-1e-4}" init_steps="${init_steps:-20}"
export lr_scheduler_type=constant_with_warmup min_lr_ratio=1.0 mlp_lr_scale=1.0 weight_decay="${weight_decay:-0}"
export grad_accm="${grad_accm:-1}" load_optimizer="${load_optimizer:-model}"
export num_imgs=1 seq_len="${seq_len:-8192}" max_num_frame=1 min_num_frame=1 dataset_replacement=true
export CONV_STYLE=sensenovalm2-chat-v3 thinking_method=tag LLM_DATA_WEIGHTS=0
export gen_image_size="${gen_image_size:-2048}"
export max_pixels=$((gen_image_size ** 2)) min_pixels=65536
export max_pixels_gen="${max_pixels_gen:-$max_pixels}"
export min_pixels_gen="${min_pixels_gen:-$((max_pixels_gen * 97 / 100))}"
export mot_random_init=false freeze_llm=true freeze_backbone=true freeze_mlp=true
export ce_loss_weight=0 enable_und_loss=false
export cfg_img_uncond_drop_prob=0 cfg_txtimg_uncond_drop_prob="${cfg_txtimg_uncond_drop_prob:-0.1}"
export cfg_is_uncond_drop_independent=false

"$python" -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" \
    --nnodes="${NNODES:-1}" --node_rank="${NODE_RANK:-0}" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" \
    "$here/train_sensenovau1.py" --config "$here/configs/sensenovavl_qwen3_gen/sensenovau1_8b_mot_lora.py" \
    --launcher torch --seed "${SEED:-42}" --backend nccl

if [[ ${NODE_RANK:-0} == 0 ]]; then
    "$python" "$here/tools/export_lora_to_hf.py" --src "$run/$total_steps/lora_state.pt" --tgt "$run/$total_steps"
fi
