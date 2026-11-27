#!/usr/bin/env bash
set -euo pipefail

# Submit the short training -> resume -> export validation to PAI or x2i.
REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
ACTION="${1:---dry-run}"
case "${ACTION}" in --dry-run|--submit) ;; *) echo 'Use --dry-run or --submit.' >&2; exit 2 ;; esac
(( $# <= 1 )) || { echo 'Too many arguments.' >&2; exit 2; }

AEC2_NAME="${AEC2_NAME:-pai}"
case "${AEC2_NAME}" in
    pai) WORKSPACE_NAME="${WORKSPACE_NAME:-pai-workspace}" ;;
    x2i) WORKSPACE_NAME="${WORKSPACE_NAME:-aigc}" ;;
    *) : "${WORKSPACE_NAME:?Set WORKSPACE_NAME for this cluster}" ;;
esac
JOB_PRIORITY="${JOB_PRIORITY:-HIGHEST}"
QUOTA_TYPE="${QUOTA_TYPE:-spot}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
[[ "${NPROC_PER_NODE}" =~ ^(1|2|4|8)$ ]] || { echo 'NPROC_PER_NODE must be 1, 2, 4 or 8.' >&2; exit 2; }
WORKER_SPEC="${WORKER_SPEC:-N6lS.Iu.I80.${NPROC_PER_NODE}}"
JOB_NAME="${JOB_NAME:-u1_lora_validate_${AEC2_NAME}_$(date +%Y%m%d_%H%M%S)_$$}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_DIR}/training/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/aigc/yanglei/models/SenseNova-U1-8B-MoT-SFT}"
DATA_META="${DATA_META:-${REPO_DIR}/training/data/disney_princess_lora/disney_princess_meta.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/training/RUN/lora_validation/${JOB_NAME}}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-registry.ms-sc-01.maoshanwangtech.com/ccr_2/cogvideox:20241128-19h44m09s}"
STORAGE_MOUNT="${STORAGE_MOUNT:-c83d08bc-2965-11ef-b8c5-929f74fd8884:/mnt/aigc/}"
SMOKE_STEPS="${SMOKE_STEPS:-3}"
RESUME_STEPS="${RESUME_STEPS:-1}"
for count in "${SMOKE_STEPS}" "${RESUME_STEPS}"; do
    [[ "${count}" =~ ^[1-9][0-9]*$ ]] || { echo 'Step counts must be positive integers.' >&2; exit 2; }
done

# Resolve relative paths before the worker changes its working directory.
for variable in REPO_DIR PYTHON_BIN MODEL_PATH DATA_META OUTPUT_ROOT; do
    value="${!variable}"
    if [[ "${value}" != /* ]]; then printf -v "${variable}" '%s/%s' "${PWD}" "${value}"; fi
done
[[ -x "${PYTHON_BIN}" ]] || { echo "Missing interpreter: ${PYTHON_BIN}" >&2; exit 2; }
[[ -r "${MODEL_PATH}/model.safetensors.index.json" && -r "${DATA_META}" ]] || {
    echo 'Set MODEL_PATH and DATA_META to readable local model and dataset files.' >&2; exit 2;
}

SOURCE_COMMIT="$(git -C "${REPO_DIR}" rev-parse HEAD)"
worker=(env "REPO_DIR=${REPO_DIR}" "PYTHON_BIN=${PYTHON_BIN}" "MODEL_PATH=${MODEL_PATH}"
    "SOURCE_COMMIT=${SOURCE_COMMIT}"
    "DATA_META=${DATA_META}" "OUTPUT_ROOT=${OUTPUT_ROOT}" "NPROC_PER_NODE=${NPROC_PER_NODE}"
    "SMOKE_STEPS=${SMOKE_STEPS}" "RESUME_STEPS=${RESUME_STEPS}"
    bash "${REPO_DIR}/training/shell/train_u1/validate_lora.sh")
remote_command="set -eu; echo 'Starting SenseNova-U1 LoRA validation'; "
for arg in "${worker[@]}"; do remote_command+="'${arg//\'/\'\\\'\'}' "; done
command=(sco acp jobs create "--workspace-name=${WORKSPACE_NAME}" "--aec2-name=${AEC2_NAME}"
    "--job-name=${JOB_NAME}" "--priority=${JOB_PRIORITY}" "--quota-type=${QUOTA_TYPE}"
    "--container-image-url=${CONTAINER_IMAGE}" "--storage-mount=${STORAGE_MOUNT}"
    --training-framework=pytorch --worker-nodes=1 "--worker-spec=${WORKER_SPEC}"
    "--command=${remote_command}")
if [[ "${ACTION}" == --dry-run ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

# Only the fresh run directory is made writable across the worker's mapped UID.
[[ ! -e "${OUTPUT_ROOT}" && ! -L "${OUTPUT_ROOT}" ]] || {
    echo 'OUTPUT_ROOT already exists; choose a new run directory.' >&2; exit 2;
}
"${PYTHON_BIN}" - "${OUTPUT_ROOT}" <<'PY'
import pathlib
import stat
import sys

# SCO workers can run under a different mapped UID on the shared mount.
for parent in pathlib.Path(sys.argv[1]).parents:
    if parent.exists() and not parent.stat().st_mode & stat.S_IXOTH:
        raise SystemExit(f'Worker cannot traverse {parent}: choose OUTPUT_ROOT under an accessible parent.')
PY
mkdir -p -- "$(dirname -- "${OUTPUT_ROOT}")"
mkdir -- "${OUTPUT_ROOT}"
chmod 1777 "${OUTPUT_ROOT}"
"${command[@]}" | tee "${OUTPUT_ROOT}/submission.txt"
