#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

MODEL=""
DATASET="pgps9k"
TEST=""
OUTPUT=""
IMAGE_ROOT=""
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
BATCH_SIZE="4"
EVAL_TYPE="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --test) TEST="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --image_root) IMAGE_ROOT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --eval_type) EVAL_TYPE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash scripts/eval_greedy.sh --dataset pgps9k --model outputs/model/pgps9k/sft/checkpoint-XXXX"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Missing required --model." >&2
  exit 1
fi

if [[ -z "${TEST}" ]]; then
  TEST="data/test/${DATASET}/test.jsonl"
fi

if [[ -z "${OUTPUT}" ]]; then
  OUTPUT="outputs/eval/${DATASET}/greedy_eval.json"
fi

export CUDA_VISIBLE_DEVICES="${GPUS}"
EVAL_ARGS=(
  --model_path "${MODEL}" \
  --prompt_path "${TEST}" \
  --output_path "${OUTPUT}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_type "${EVAL_TYPE}" \
  --sampling_type greedy \
  --num_return_sequences 1
)
[[ -n "${IMAGE_ROOT}" ]] && EVAL_ARGS+=(--image_root "${IMAGE_ROOT}")

python src/retts_pgp/eval/evaluate.py "${EVAL_ARGS[@]}"
