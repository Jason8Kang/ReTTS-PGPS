#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

MODEL=""
DATASET="pgps9k"
TEST=""
OUT_DIR=""
IMAGE_ROOT=""
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
BATCH_SIZE="4"
DEPTH="10"
EVAL_TYPE="auto"
INSTRUCTION_CONFIG="configs/mte_trace_instructions.tsv"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --test) TEST="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --image_root) IMAGE_ROOT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --depth) DEPTH="$2"; shift 2 ;;
    --eval_type) EVAL_TYPE="$2"; shift 2 ;;
    --instruction_config) INSTRUCTION_CONFIG="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash scripts/run_mte_generation.sh --dataset pgps9k --model outputs/model/pgps9k/mte_sft --depth 10"
      echo "The model must be trained with scripts/train_mte_sft.sh so it has seen the four trace instructions."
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

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="outputs/eval/${DATASET}/mte"
fi

mkdir -p "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPUS}"

if [[ ! -f "${INSTRUCTION_CONFIG}" ]]; then
  echo "Instruction config does not exist: ${INSTRUCTION_CONFIG}" >&2
  exit 1
fi

LABELS=()
INSTRUCTIONS=()
while IFS=$'\t' read -r label _trace instruction; do
  [[ -z "${label}" || "${label}" == \#* ]] && continue
  LABELS+=("${label}")
  INSTRUCTIONS+=("${instruction}")
done < "${INSTRUCTION_CONFIG}"

if [[ "${#LABELS[@]}" -ne 4 ]]; then
  echo "Instruction config must contain exactly four trace rows: ${INSTRUCTION_CONFIG}" >&2
  exit 1
fi

for i in "${!LABELS[@]}"; do
  label="${LABELS[$i]}"
  instruction="${INSTRUCTIONS[$i]}"
  EVAL_ARGS=(
    --model_path "${MODEL}" \
    --prompt_path "${TEST}" \
    --output_path "${OUT_DIR}/${label}-top${DEPTH}.json" \
    --batch_size "${BATCH_SIZE}" \
    --eval_type "${EVAL_TYPE}" \
    --sampling_type beam_search \
    --num_return_sequences "${DEPTH}" \
    --trace_instruction "${instruction}"
  )
  [[ -n "${IMAGE_ROOT}" ]] && EVAL_ARGS+=(--image_root "${IMAGE_ROOT}")
  python src/retts_pgp/eval/evaluate.py "${EVAL_ARGS[@]}"
done

MODEL_FILES="${OUT_DIR}/program-top${DEPTH}.json;${OUT_DIR}/pal-top${DEPTH}.json;${OUT_DIR}/cot_program-top${DEPTH}.json;${OUT_DIR}/cot_pal-top${DEPTH}.json"
COT_PAL_FILE="${OUT_DIR}/cot_pal-top${DEPTH}.json"
python src/retts_pgp/eval/standard_mte.py \
  --model_files "${MODEL_FILES}" \
  --cot_pal_file "${COT_PAL_FILE}" \
  --k_value "${DEPTH}" \
  --output_file "${OUT_DIR}/standard_mte-top${DEPTH}.json"
python src/retts_pgp/eval/cg_mte.py \
  --model_files "${MODEL_FILES}" \
  --cot_pal_file "${COT_PAL_FILE}" \
  --k_value "${DEPTH}" \
  --output_file "${OUT_DIR}/cg_mte-top${DEPTH}.json"
