#!/usr/bin/env bash
# Submit real U1.6 area-budgeted training, held-out stopping and matched renders.
set -euo pipefail
REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
ACTION="${1:---dry-run}"
case "${ACTION}" in --dry-run|--submit) ;; *) echo 'Use --dry-run or --submit.' >&2; exit 2 ;; esac
(( $# <= 1 )) || exit 2
AEC2_NAME="${AEC2_NAME:-pai}" WORKSPACE_NAME="${WORKSPACE_NAME:-pai-workspace}"
JOB_PRIORITY="${JOB_PRIORITY:-HIGHEST}" QUOTA_TYPE="${QUOTA_TYPE:-spot}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
[[ "${NPROC_PER_NODE}" =~ ^(1|2|4|8)$ ]] || exit 2
WORKER_SPEC="${WORKER_SPEC:-N6lS.Iu.I80.${NPROC_PER_NODE}}"
JOB_NAME="${JOB_NAME:-u16_lora_2k_$(date +%Y%m%d_%H%M%S)_$$}"
MODEL_PATH="${MODEL_PATH:-/mnt/aigc/yanglei/models/SenseNova-U1.6-8B-MoT}"
DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/training/data/disney_princess_lora_2k}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/training/RUN/lora_style/${JOB_NAME}}"
TRAIN_PYTHON="${TRAIN_PYTHON:-${REPO_DIR}/training/.venv/bin/python}"
INFER_PYTHON="${INFER_PYTHON:-${REPO_DIR}/.venv/bin/python}"
MAX_STEPS="${MAX_STEPS:-2000}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-registry.ms-sc-01.maoshanwangtech.com/ccr_2/cogvideox:20241128-19h44m09s}"
STORAGE_MOUNT="${STORAGE_MOUNT:-c83d08bc-2965-11ef-b8c5-929f74fd8884:/mnt/aigc/}"
for variable in REPO_DIR MODEL_PATH DATA_ROOT OUTPUT_ROOT TRAIN_PYTHON INFER_PYTHON; do
    value="${!variable}"
    if [[ "${value}" != /* ]]; then printf -v "${variable}" '%s/%s' "${PWD}" "${value}"; fi
done
[[ -x "${TRAIN_PYTHON}" && -x "${INFER_PYTHON}" ]] || { echo 'Missing training/inference interpreter.' >&2; exit 2; }
"${TRAIN_PYTHON}" - "${MODEL_PATH}" "${DATA_ROOT}" "${OUTPUT_ROOT}" <<'PY'
import json
import pathlib
import stat
import sys
model, data, output = map(pathlib.Path, sys.argv[1:])
index = json.loads((model / 'model.safetensors.index.json').read_text())
source = json.loads((model / 'source_revision.json').read_text())
if source.get('repo_id') != 'sensenova/SenseNova-U1.6-8B-MoT' or not source.get('revision'):
    raise SystemExit('U1.6 model source revision is required.')
for filename in set(index['weight_map'].values()):
    if not (model / filename).is_file():
        raise SystemExit(f'Missing checkpoint shard: {filename}')
for name in ('train_meta.json', 'val_meta.json', 'eval_prompts.jsonl'):
    if not (data / name).is_file():
        raise SystemExit(f'Missing prepared dataset file: {data / name}')
for parent in output.parents:
    if parent.exists() and not parent.stat().st_mode & stat.S_IXOTH:
        raise SystemExit(f'Worker cannot traverse {parent}; choose another OUTPUT_ROOT.')
PY
SOURCE_COMMIT="$(git -C "${REPO_DIR}" rev-parse HEAD)"
worker=(env "REPO_DIR=${REPO_DIR}" "MODEL_PATH=${MODEL_PATH}" "DATA_ROOT=${DATA_ROOT}"
    "OUTPUT_ROOT=${OUTPUT_ROOT}" "TRAIN_PYTHON=${TRAIN_PYTHON}" "INFER_PYTHON=${INFER_PYTHON}"
    "SOURCE_COMMIT=${SOURCE_COMMIT}" "NPROC_PER_NODE=${NPROC_PER_NODE}" "MAX_STEPS=${MAX_STEPS}"
    "LORA_EVAL_EVERY=${LORA_EVAL_EVERY:-50}" "LORA_EVAL_MIN_STEPS=${LORA_EVAL_MIN_STEPS:-200}"
    "LORA_EVAL_PATIENCE=${LORA_EVAL_PATIENCE:-5}" "LORA_EVAL_REL_MIN_DELTA=${LORA_EVAL_REL_MIN_DELTA:-0.01}"
    "LORA_EVAL_NOISE_REPEATS=${LORA_EVAL_NOISE_REPEATS:-2}" "lr=${lr:-1e-4}"
    "LORA_RESOLUTION_MODE=${LORA_RESOLUTION_MODE:-native_area}"
    "max_pixels_gen=${max_pixels_gen:-4194304}" "min_pixels_gen=${min_pixels_gen:-4068474}"
    "WARMUP_STEPS=${WARMUP_STEPS:-20}"
    "lora_r=${lora_r:-32}" "lora_alpha=${lora_alpha:-32}"
    "RENDER_STEPS=${RENDER_STEPS:-50}" "ATTN_BACKEND=${ATTN_BACKEND:-sdpa}"
    "PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}"
    bash "${REPO_DIR}/training/shell/train_u1/train_lora_style.sh")
remote_command="set -eu; echo 'Starting U1.6 2K style training'; "
for arg in "${worker[@]}"; do remote_command+="'${arg//\'/\'\\\'\'}' "; done
command=(sco acp jobs create "--workspace-name=${WORKSPACE_NAME}" "--aec2-name=${AEC2_NAME}"
    "--job-name=${JOB_NAME}" "--priority=${JOB_PRIORITY}" "--quota-type=${QUOTA_TYPE}"
    "--container-image-url=${CONTAINER_IMAGE}" "--storage-mount=${STORAGE_MOUNT}"
    --training-framework=pytorch --worker-nodes=1 "--worker-spec=${WORKER_SPEC}"
    "--command=${remote_command}")
if [[ "${ACTION}" == --dry-run ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
[[ ! -e "${OUTPUT_ROOT}" && ! -L "${OUTPUT_ROOT}" ]] || { echo 'Choose a fresh OUTPUT_ROOT.' >&2; exit 2; }
mkdir -p -- "$(dirname -- "${OUTPUT_ROOT}")"
mkdir -- "${OUTPUT_ROOT}"
chmod 1777 "${OUTPUT_ROOT}"
"${command[@]}" | tee "${OUTPUT_ROOT}/submission.txt"
