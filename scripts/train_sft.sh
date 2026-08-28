#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

DATASET="pgps9k"
DATASET_NAME=""
MODEL=""
OUTPUT=""
CONFIG=""
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
EPOCHS=""
BATCH_SIZE=""
GRAD_ACCUM=""
GLOBAL_BATCH_SIZE=""
MAX_SEQ_LENGTH=""
LR=""
SAVE_TOTAL_LIMIT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --dataset_name) DATASET_NAME="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --gradient_accumulation_steps) GRAD_ACCUM="$2"; shift 2 ;;
    --global_batch_size) GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --max_seq_length) MAX_SEQ_LENGTH="$2"; shift 2 ;;
    --learning_rate) LR="$2"; shift 2 ;;
    --save_total_limit) SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash scripts/train_sft.sh --dataset pgps9k --model Qwen/Qwen3-VL-8B-Instruct [--config configs/qwen3_vl_8b_sft.yaml] [--output outputs/model/pgps9k/sft] [--gpus 0,1,2,3,4,5,6,7]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Missing required --model." >&2
  exit 1
fi

MODEL_KEY="${MODEL,,}"
DEFAULT_CONFIG=""
DEFAULT_BATCH_SIZE=""
if [[ "${MODEL_KEY}" == *"qwen2-vl-2b"* ]]; then
  DEFAULT_CONFIG="configs/qwen2_vl_2b_sft.yaml"
  DEFAULT_BATCH_SIZE="8"
elif [[ "${MODEL_KEY}" == *"qwen2.5-vl-3b"* || "${MODEL_KEY}" == *"qwen2_5-vl-3b"* ]]; then
  DEFAULT_CONFIG="configs/qwen2_5_vl_3b_sft.yaml"
  DEFAULT_BATCH_SIZE="6"
elif [[ "${MODEL_KEY}" == *"qwen3-vl-8b"* || "${MODEL_KEY}" == *"qwen3_vl-8b"* ]]; then
  DEFAULT_CONFIG="configs/qwen3_vl_8b_sft.yaml"
  DEFAULT_BATCH_SIZE="4"
fi

if [[ -z "${CONFIG}" ]]; then
  if [[ -z "${DEFAULT_CONFIG}" ]]; then
    echo "Cannot infer an SFT config for '${MODEL}'. Supported public models: Qwen2-VL-2B, Qwen2.5-VL-3B, and Qwen3-VL-8B. For a renamed local checkpoint, pass --config explicitly." >&2
    exit 2
  fi
  CONFIG="${DEFAULT_CONFIG}"
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "SFT config does not exist: ${CONFIG}" >&2
  exit 1
fi

if [[ -z "${DATASET_NAME}" ]]; then
  case "${DATASET}" in
    pgps9k)
      DATASET_NAME="data/train/pgps9k/Program;data/train/pgps9k/COT-program;data/train/pgps9k/PAL;data/train/pgps9k/COT-PAL"
      ;;
    geometry3k)
      DATASET_NAME="data/train/geometry3k/Program;data/train/geometry3k/COT-program;data/train/geometry3k/PAL;data/train/geometry3k/COT-PAL"
      ;;
    geoqa)
      DATASET_NAME="data/train/geoqa/Program;data/train/geoqa/COT-program;data/train/geoqa/PAL;data/train/geoqa/COT-PAL"
      ;;
    *)
      echo "Unknown --dataset '${DATASET}'. Use pgps9k, geometry3k, geoqa, or pass --dataset_name explicitly." >&2
      exit 1
      ;;
  esac
fi

if [[ -z "${OUTPUT}" ]]; then
  OUTPUT="outputs/model/${DATASET}/sft"
fi

export CUDA_VISIBLE_DEVICES="${GPUS}"
NUM_PROCESSES="$(awk -F, '{print NF}' <<< "${GPUS}")"

config_value() {
  local key="$1"
  awk -F: -v key="${key}" '$1 == key {gsub(/[[:space:]]/, "", $2); print $2; exit}' "${CONFIG}"
}

if [[ -z "${BATCH_SIZE}" ]]; then
  BATCH_SIZE="${DEFAULT_BATCH_SIZE:-$(config_value per_device_train_batch_size)}"
fi
if [[ -z "${BATCH_SIZE}" ]]; then
  echo "No per-device batch size was provided or found in ${CONFIG}." >&2
  exit 1
fi

if [[ -z "${GRAD_ACCUM}" ]]; then
  if [[ -n "${GLOBAL_BATCH_SIZE}" ]]; then
    MICRO_BATCH_SIZE=$((NUM_PROCESSES * BATCH_SIZE))
    if (( GLOBAL_BATCH_SIZE % MICRO_BATCH_SIZE != 0 )); then
      echo "--global_batch_size must be divisible by num_gpus * batch_size (${MICRO_BATCH_SIZE})." >&2
      exit 1
    fi
    GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / MICRO_BATCH_SIZE))
  else
    GRAD_ACCUM="$(config_value gradient_accumulation_steps)"
  fi
fi
if [[ -z "${GRAD_ACCUM}" ]]; then
  echo "No gradient accumulation value was provided or found in ${CONFIG}." >&2
  exit 1
fi
EFFECTIVE_BATCH_SIZE=$((NUM_PROCESSES * BATCH_SIZE * GRAD_ACCUM))
if [[ -n "${GLOBAL_BATCH_SIZE}" && "${EFFECTIVE_BATCH_SIZE}" -ne "${GLOBAL_BATCH_SIZE}" ]]; then
  echo "--gradient_accumulation_steps produces global batch ${EFFECTIVE_BATCH_SIZE}, not ${GLOBAL_BATCH_SIZE}." >&2
  exit 1
fi

TRAIN_ARGS=(
  --config "${CONFIG}"
  --model_name_or_path "${MODEL}"
  --dataset_name "${DATASET_NAME}"
  --output_dir "${OUTPUT}"
)
[[ -n "${MAX_SEQ_LENGTH}" ]] && TRAIN_ARGS+=(--max_seq_length "${MAX_SEQ_LENGTH}")
[[ -n "${EPOCHS}" ]] && TRAIN_ARGS+=(--num_train_epochs "${EPOCHS}")
TRAIN_ARGS+=(--per_device_train_batch_size "${BATCH_SIZE}")
TRAIN_ARGS+=(--gradient_accumulation_steps "${GRAD_ACCUM}")
[[ -n "${LR}" ]] && TRAIN_ARGS+=(--learning_rate "${LR}")
[[ -n "${SAVE_TOTAL_LIMIT}" ]] && TRAIN_ARGS+=(--save_total_limit "${SAVE_TOTAL_LIMIT}")

echo "SFT config: ${CONFIG}"
echo "Effective global batch size: ${EFFECTIVE_BATCH_SIZE} (${NUM_PROCESSES} GPUs x ${BATCH_SIZE} per device x ${GRAD_ACCUM} accumulation)"

accelerate launch \
  --config_file configs/zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  src/retts_pgp/train/sft.py \
  "${TRAIN_ARGS[@]}"
