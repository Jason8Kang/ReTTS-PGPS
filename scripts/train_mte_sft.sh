#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DATASET="pgps9k"
DATA_DIR="data"
INSTRUCTIONS_DATA_DIR="instructions_data"
MODEL=""
OUTPUT=""
CONFIG=""
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
EPOCHS="10"
BATCH_SIZE=""
GRAD_ACCUM=""
GLOBAL_BATCH_SIZE=""
OVERWRITE_DATA="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --data_dir) DATA_DIR="$2"; shift 2 ;;
    --instructions_data_dir) INSTRUCTIONS_DATA_DIR="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --gradient_accumulation_steps) GRAD_ACCUM="$2"; shift 2 ;;
    --global_batch_size) GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --overwrite_data) OVERWRITE_DATA="true"; shift ;;
    -h|--help)
      echo "Usage: bash scripts/train_mte_sft.sh --dataset pgps9k --model Qwen/Qwen3-VL-8B-Instruct [--output outputs/model/pgps9k/mte_sft]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Missing required --model." >&2
  exit 1
fi

case "${DATASET}" in
  pgps9k|geometry3k|geoqa) ;;
  *) echo "Unsupported --dataset '${DATASET}'." >&2; exit 1 ;;
esac

if [[ -z "${OUTPUT}" ]]; then
  OUTPUT="outputs/model/${DATASET}/mte_sft"
fi

PREPARE_ARGS=(
  --data_dir "${DATA_DIR}"
  --output_dir "${INSTRUCTIONS_DATA_DIR}"
  --datasets "${DATASET}"
)
[[ "${OVERWRITE_DATA}" == "true" ]] && PREPARE_ARGS+=(--overwrite)
python scripts/prepare_mte_training_data.py "${PREPARE_ARGS[@]}"
python scripts/prepare_mte_training_data.py \
  --data_dir "${DATA_DIR}" \
  --output_dir "${INSTRUCTIONS_DATA_DIR}" \
  --datasets "${DATASET}" \
  --check_only

MTE_DATASET_NAME="${INSTRUCTIONS_DATA_DIR}/train/${DATASET}/Program;${INSTRUCTIONS_DATA_DIR}/train/${DATASET}/COT-program;${INSTRUCTIONS_DATA_DIR}/train/${DATASET}/PAL;${INSTRUCTIONS_DATA_DIR}/train/${DATASET}/COT-PAL"
TRAIN_ARGS=(
  --dataset "${DATASET}"
  --dataset_name "${MTE_DATASET_NAME}"
  --model "${MODEL}"
  --output "${OUTPUT}"
  --gpus "${GPUS}"
  --epochs "${EPOCHS}"
)
[[ -n "${CONFIG}" ]] && TRAIN_ARGS+=(--config "${CONFIG}")
[[ -n "${BATCH_SIZE}" ]] && TRAIN_ARGS+=(--batch_size "${BATCH_SIZE}")
[[ -n "${GRAD_ACCUM}" ]] && TRAIN_ARGS+=(--gradient_accumulation_steps "${GRAD_ACCUM}")
[[ -n "${GLOBAL_BATCH_SIZE}" ]] && TRAIN_ARGS+=(--global_batch_size "${GLOBAL_BATCH_SIZE}")

echo "Training instruction-conditioned MTE model on ${MTE_DATASET_NAME}"
bash scripts/train_sft.sh "${TRAIN_ARGS[@]}"
