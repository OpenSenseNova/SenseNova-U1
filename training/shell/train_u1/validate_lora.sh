#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_DIR}/training/.venv/bin/python}"
export PYTHON_BIN
: "${MODEL_PATH:?Set MODEL_PATH}" "${DATA_META:?Set DATA_META}" "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
SMOKE_STEPS="${SMOKE_STEPS:-3}"
RESUME_STEPS="${RESUME_STEPS:-1}"
mkdir -p -- "${OUTPUT_ROOT}"
exec > >(tee "${OUTPUT_ROOT}/validation.log") 2>&1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export XDG_CACHE_HOME
XDG_CACHE_HOME="$(mktemp -d /tmp/sensenova-lora.XXXXXX)"
export HF_HOME="${XDG_CACHE_HOME}/huggingface" TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export PYTHONPATH="${REPO_DIR}/training${PYTHONPATH:+:${PYTHONPATH}}"
export NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT:-29500}"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE LOCAL_SIZE
export NPROC_PER_NODE
export MODEL_NAME_OR_PATH="${MODEL_PATH}" VOCAB_FILE="${MODEL_PATH}" TOKENIZER_PATH="${MODEL_PATH}"
export mm_data_path="${DATA_META}" TRAIN_WORK_DIR="${OUTPUT_ROOT}"
export wp_size="${NPROC_PER_NODE}" tp_size=1 pp_size=1
export num_imgs=2 seq_len=2048 max_sample_tokens=2048 num_workers=1 init_steps=0
export min_pixels_gen=65536 max_pixels_gen=65536
export lora_r=8 lora_alpha=8
cd "${OUTPUT_ROOT}"

"${PYTHON_BIN}" - "${REPO_DIR}" "${NPROC_PER_NODE}" <<'PY'
import hashlib
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys
import torch
import flash_attn

root = pathlib.Path(sys.argv[1])
expected = int(sys.argv[2])
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.cuda.device_count() == expected, (torch.cuda.device_count(), expected)
versions = {name: importlib.metadata.version(name) for name in
            ('torch', 'transformers', 'flash-attn', 'safetensors')}
assert versions['torch'].split('+')[0] == '2.5.1', versions
assert versions['transformers'].startswith('4.43.'), versions
files = []
for directory, subdirs, names in os.walk(root / 'training'):
    subdirs[:] = [name for name in subdirs if not name.startswith('.') and name != '__pycache__']
    files.extend(pathlib.Path(directory) / name for name in names if name.endswith('.py'))
files.extend(root.glob('training/shell/train_u1/*lora*.sh'))
provenance = {
    'versions': versions,
    'commit': os.environ.get('SOURCE_COMMIT', 'unrecorded'),
    'gpus': [torch.cuda.get_device_name(i) for i in range(expected)],
    'driver': subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines(),
    'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
}
pathlib.Path('environment.json').write_text(json.dumps(provenance, indent=2))
print('Validation environment:', versions, provenance['gpus'], flush=True)
PY

export JOB_NAME=initial LAUNCH_TIME=validation_initial
export total_steps="${SMOKE_STEPS}" auto_resume=false resume_ds=false
unset MODEL_ONLY_FOLDER
timeout 45m bash "${REPO_DIR}/training/shell/train_u1/8B_lora.sh" 2>&1 | tee initial.log
initial_checkpoint="${OUTPUT_ROOT}/RUN/initial/${SMOKE_STEPS}"
[[ -s "${initial_checkpoint}/lora_state.pt" ]] || { echo "Missing checkpoint: ${initial_checkpoint}"; exit 1; }

export JOB_NAME=resumed LAUNCH_TIME=validation_resumed
export total_steps=$((SMOKE_STEPS + RESUME_STEPS))
export MODEL_ONLY_FOLDER="${initial_checkpoint}" load_optimizer=all resume_ds=true
timeout 45m bash "${REPO_DIR}/training/shell/train_u1/8B_lora.sh" 2>&1 | tee resumed.log
final_checkpoint="${OUTPUT_ROOT}/RUN/resumed/${total_steps}/lora_state.pt"
[[ -s "${final_checkpoint}" ]] || { echo "Missing checkpoint: ${final_checkpoint}"; exit 1; }
"${PYTHON_BIN}" "${REPO_DIR}/training/tools/export_lora_to_hf.py" \
    --src "${final_checkpoint}" --tgt "${OUTPUT_ROOT}/adapter" --format both \
    --base_model_name_or_path "${MODEL_PATH}"
# safetensors creates mode-0600 files; make this run's exports readable by
# the submitting user, whose UID can differ from the SCO worker's UID.
chmod a+r "${OUTPUT_ROOT}/adapter/adapter_model.safetensors" "${OUTPUT_ROOT}/adapter/lora.safetensors"
"${PYTHON_BIN}" "${REPO_DIR}/training/tools/validate_lora_checkpoint.py" \
    --checkpoint "${final_checkpoint}" --export-dir "${OUTPUT_ROOT}/adapter" \
    --previous-checkpoint "${initial_checkpoint}" \
    --report "${OUTPUT_ROOT}/checkpoint_validation.json"
echo 'LORA_VALIDATION_SUCCEEDED'
