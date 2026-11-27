#!/usr/bin/env bash
set -euo pipefail
: "${REPO_DIR:?}" "${MODEL_PATH:?}" "${DATA_ROOT:?}" "${OUTPUT_ROOT:?}"
: "${TRAIN_PYTHON:?}" "${INFER_PYTHON:?}" "${NPROC_PER_NODE:?}"
cd "${OUTPUT_ROOT}"
exec > >(tee run.log) 2>&1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4
export XDG_CACHE_HOME
XDG_CACHE_HOME="$(mktemp -d /tmp/u16-lora.XXXXXX)"
export HF_HOME="${XDG_CACHE_HOME}/huggingface" TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/training${PYTHONPATH:+:${PYTHONPATH}}"
export NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT:-29500}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 TORCH_NCCL_AVOID_RECORD_STREAMS=1
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE LOCAL_SIZE
"${TRAIN_PYTHON}" - "${REPO_DIR}" "${MODEL_PATH}" "${DATA_ROOT}" <<'PY'
import hashlib, importlib.metadata, json, os, pathlib, subprocess, sys
import torch
import flash_attn
root, model, data = map(pathlib.Path, sys.argv[1:])
assert torch.cuda.is_available() and torch.cuda.device_count() == int(os.environ['NPROC_PER_NODE'])
assert torch.__version__.split('+')[0] == '2.5.1'
files = []
for directory, dirs, names in os.walk(root / 'training'):
    dirs[:] = [name for name in dirs if not name.startswith('.') and name not in ('RUN', 'data', '__pycache__')]
    files.extend(pathlib.Path(directory) / name for name in names if name.endswith(('.py', '.sh', '.json')))
provenance = {
    'source_commit': os.environ['SOURCE_COMMIT'],
    'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    'model': json.loads((model / 'source_revision.json').read_text()),
    'model_path': str(model), 'data_report': json.loads((data / 'dataset_report.json').read_text()),
    'train_versions': {name: importlib.metadata.version(name) for name in ('torch','transformers','flash-attn')},
    'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    'drivers': subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).splitlines(),
    'resolution_policy': {
        'mode': os.environ.get('LORA_RESOLUTION_MODE', 'native_area'),
        'target_pixels': int(os.environ.get('max_pixels_gen', str(2048**2))),
        'min_pixels': int(os.environ.get('min_pixels_gen', str(int(.97*2048**2)))),
        'alignment': 32, 'crop': os.environ.get('LORA_RESOLUTION_MODE') == 'square_crop',
    },
    'max_steps': int(os.environ['MAX_STEPS']),
    'lora_rank': int(os.environ['lora_r']), 'lora_alpha': float(os.environ['lora_alpha']),
    'learning_rate': float(os.environ['lr']),
}
pathlib.Path('environment.json').write_text(json.dumps(provenance,indent=2))
print('TRAINING_ENVIRONMENT_READY', provenance['train_versions'], flush=True)
PY
"${INFER_PYTHON}" -B -c 'import torch, transformers, sensenova_u1; assert torch.cuda.is_available(); print("INFERENCE_ENVIRONMENT_READY", torch.__version__, transformers.__version__)'
export PYTHON_BIN="${TRAIN_PYTHON}" TRAIN_WORK_DIR="${OUTPUT_ROOT}"
export MODEL_NAME_OR_PATH="${MODEL_PATH}" mm_data_path="${DATA_ROOT}/train_meta.json"
export VAL_DATA_META="${DATA_ROOT}/val_meta.json" LORA_EVAL_OUTPUT_DIR="${OUTPUT_ROOT}/validation"
export JOB_NAME=training LAUNCH_TIME=style_training total_steps="${MAX_STEPS}" auto_resume=false resume_ds=false
export wp_size="${NPROC_PER_NODE}" tp_size=1 pp_size=1 gen_image_size="${gen_image_size:-2048}"
export LORA_RESOLUTION_MODE="${LORA_RESOLUTION_MODE:-native_area}"
export max_pixels_gen="${max_pixels_gen:-$((gen_image_size * gen_image_size))}"
export min_pixels_gen="${min_pixels_gen:-$((max_pixels_gen * 97 / 100))}"
export checkpoint_every="${LORA_EVAL_EVERY}" num_workers=2 init_steps="${WARMUP_STEPS:-20}"
stage=1
while true; do
    bash "${REPO_DIR}/training/shell/train_u1/U1.6_8B_lora.sh" 2>&1 | tee "train_stage_${stage}.log"
    stop_status="$("${TRAIN_PYTHON}" -c 'import json; print(json.load(open("validation/stopping_report.json"))["status"])')"
    if [[ "${stop_status}" == validation_plateau ]]; then break; fi
    [[ "${stop_status}" == step_budget_exhausted ]] || { echo "Unexpected stop: ${stop_status}"; exit 1; }
    # The short preflight also exercises one complete optimizer/data-state resume.
    if [[ "${PREFLIGHT_ONLY:-0}" == 1 && "${stage}" -ge 2 ]]; then break; fi
    stopped_step="$("${TRAIN_PYTHON}" -c 'import json; print(json.load(open("validation/stopping_report.json"))["stopped_step"])')"
    if (( stopped_step < total_steps )); then
        echo 'Training stopped before its step budget; refusing to override an external stop.'
        exit 1
    fi
    export MODEL_ONLY_FOLDER="${OUTPUT_ROOT}/RUN/training/${stopped_step}"
    [[ -f "${MODEL_ONLY_FOLDER}/lora_state.pt" ]] || { echo 'Continuation checkpoint missing.'; exit 1; }
    export load_optimizer=all resume_ds=true auto_resume=false
    export total_steps=$((total_steps + MAX_STEPS))
    stage=$((stage + 1))
    printf 'CONTINUE_TRAINING checkpoint=%s total_steps=%s stage=%s\n' "${MODEL_ONLY_FOLDER}" "${total_steps}" "${stage}" | tee -a continuation.log
done

"${TRAIN_PYTHON}" - <<'PY'
import json
from pathlib import Path
report=json.loads(Path('validation/stopping_report.json').read_text())
last=Path('RUN/training') / str(report['stopped_step'])
best=Path(report['best_checkpoint']) if report['best_checkpoint'] else None
Path('selected_checkpoints.json').write_text(json.dumps({'best':str(best.resolve()) if best else None,'last':str(last.resolve()),'best_is_untrained_base':report['best_is_untrained_base']},indent=2))
print('TRAINING_STOP_REASON', report['status'], 'BEST_STEP', report['best_step'], flush=True)
PY
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
    # Two sampling steps only test actual 2K inference and native adapter loading.
    # These images are never used as evidence of visual quality or convergence.
    "${TRAIN_PYTHON}" - "${DATA_ROOT}/eval_prompts.jsonl" <<'PY_SELECT'
import json, pathlib, sys
samples = [json.loads(line) for line in pathlib.Path(sys.argv[1]).read_text().splitlines() if line.strip()]
selected = next((sample for sample in samples if sample['width'] != sample['height']), samples[0])
pathlib.Path('preflight_prompt.jsonl').write_text(json.dumps(selected) + '\n')
PY_SELECT
    checkpoint="$("${TRAIN_PYTHON}" -c 'import json; print(json.load(open("selected_checkpoints.json"))["last"])')"
    "${TRAIN_PYTHON}" "${REPO_DIR}/training/tools/export_lora_to_hf.py" \
        --src "${checkpoint}/lora_state.pt" --tgt "${OUTPUT_ROOT}/preflight_adapter" --format both \
        --base_model_name_or_path "${MODEL_PATH}"
    chmod a+r "${OUTPUT_ROOT}/preflight_adapter/"*.safetensors
    "${TRAIN_PYTHON}" "${REPO_DIR}/training/tools/validate_lora_checkpoint.py" \
        --checkpoint "${checkpoint}" --export-dir "${OUTPUT_ROOT}/preflight_adapter" \
        --previous-checkpoint "${OUTPUT_ROOT}/RUN/training/${MAX_STEPS}" \
        --report "${OUTPUT_ROOT}/preflight_adapter/validation.json"
    preflight_devices="${CUDA_VISIBLE_DEVICES:-0}"
    CUDA_VISIBLE_DEVICES="${preflight_devices%%,*}" "${INFER_PYTHON}" \
        "${REPO_DIR}/training/tools/render_lora_comparison.py" \
        --model-path "${MODEL_PATH}" --prompts "${OUTPUT_ROOT}/preflight_prompt.jsonl" \
        --output-dir "${OUTPUT_ROOT}/preflight_render" --num-steps 2 --attn-backend "${ATTN_BACKEND}" \
        --adapter "${OUTPUT_ROOT}/preflight_adapter/lora.safetensors"
    echo 'TRAINING_RESUME_AND_INFERENCE_PREFLIGHT_COMPLETE'
    exit 0
fi

render_phase() {
    local phase="$1" adapter="${2:-}" status=0
    local -a pids=() devices=() extra=()
    [[ -z "${adapter}" ]] || extra=(--adapter "${adapter}")
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES}"; fi
    mkdir -p "${OUTPUT_ROOT}/renders/${phase}" "${OUTPUT_ROOT}/render_logs"
    for ((rank=0; rank<NPROC_PER_NODE; rank++)); do
        CUDA_VISIBLE_DEVICES="${devices[rank]:-${rank}}" "${INFER_PYTHON}" \
            "${REPO_DIR}/training/tools/render_lora_comparison.py" \
            --model-path "${MODEL_PATH}" --prompts "${DATA_ROOT}/eval_prompts.jsonl" \
            --output-dir "${OUTPUT_ROOT}/renders/${phase}" --worker-index "${rank}" --workers "${NPROC_PER_NODE}" \
            --num-steps "${RENDER_STEPS}" --attn-backend "${ATTN_BACKEND}" "${extra[@]}" \
            > "${OUTPUT_ROOT}/render_logs/${phase}_${rank}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
    (( status == 0 )) || { echo "Rendering failed: ${phase}"; return 1; }
    echo "RENDER_PHASE_COMPLETE ${phase}"
}

render_phase baseline
for phase in best last; do
    checkpoint="$("${TRAIN_PYTHON}" -c 'import json,sys; print(json.load(open("selected_checkpoints.json"))[sys.argv[1]] or "")' "${phase}")"
    if [[ -z "${checkpoint}" ]]; then
        echo 'BEST_CHECKPOINT_IS_UNTRAINED_BASE: baseline renders represent the lowest validation loss.'
        continue
    fi
    if [[ "${phase}" == last && -d "${OUTPUT_ROOT}/renders/best" ]]; then
        best_checkpoint="$("${TRAIN_PYTHON}" -c 'import json; print(json.load(open("selected_checkpoints.json"))["best"])')"
        if [[ "${checkpoint}" == "${best_checkpoint}" ]]; then
            ln -s best "${OUTPUT_ROOT}/renders/last"
            ln -s best "${OUTPUT_ROOT}/adapters/last"
            ln -s best "${OUTPUT_ROOT}/comparisons/last"
            echo 'LAST_CHECKPOINT_EQUALS_BEST: reusing identical renders and adapter.'
            continue
        fi
    fi
    "${TRAIN_PYTHON}" "${REPO_DIR}/training/tools/export_lora_to_hf.py" \
        --src "${checkpoint}/lora_state.pt" --tgt "${OUTPUT_ROOT}/adapters/${phase}" --format both \
        --base_model_name_or_path "${MODEL_PATH}" > "export_${phase}.log" 2>&1
    chmod a+r "${OUTPUT_ROOT}/adapters/${phase}/"*.safetensors
    "${TRAIN_PYTHON}" "${REPO_DIR}/training/tools/validate_lora_checkpoint.py" \
        --checkpoint "${checkpoint}" --export-dir "${OUTPUT_ROOT}/adapters/${phase}" \
        --report "${OUTPUT_ROOT}/adapters/${phase}/validation.json" > "validate_${phase}.log"
    render_phase "${phase}" "${OUTPUT_ROOT}/adapters/${phase}/lora.safetensors"
    "${INFER_PYTHON}" "${REPO_DIR}/training/tools/summarize_lora_style.py" \
        --prompts "${DATA_ROOT}/eval_prompts.jsonl" --baseline "${OUTPUT_ROOT}/renders/baseline" \
        --adapted "${OUTPUT_ROOT}/renders/${phase}" --train-meta "${DATA_ROOT}/train_meta.json" \
        --output-dir "${OUTPUT_ROOT}/comparisons/${phase}"
done
echo 'STYLE_TRAINING_AND_RENDERING_COMPLETE'
