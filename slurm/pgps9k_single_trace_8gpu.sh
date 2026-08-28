#!/usr/bin/env bash
#SBATCH --job-name=retts-pgps9k-traces
#SBATCH --partition=gpua800
#SBATCH --qos=8a800
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EPOCHS="${EPOCHS:-10}"
DATASET="pgps9k"
TEST_PATH="${TEST_PATH:-data/test/${DATASET}/test.jsonl}"
TRACE_LIST="${TRACE_LIST:-program cot_program pal cot_pal}"
JOB_TAG="${SLURM_JOB_ID:-manual-$$}"
MODEL_ROOT="outputs/model/${DATASET}/single_trace_tmp/${JOB_TAG}"
EVAL_ROOT="outputs/eval/${DATASET}/single_trace"
CURRENT_MODEL_DIR=""
CURRENT_EVAL_TMP=""

mkdir -p logs "${MODEL_ROOT}" "${EVAL_ROOT}"
MODEL_ROOT_ABS="$(realpath -m "${MODEL_ROOT}")"

cleanup_model() {
  if [[ -z "${CURRENT_MODEL_DIR}" ]]; then
    return
  fi

  local model_dir_abs
  model_dir_abs="$(realpath -m "${CURRENT_MODEL_DIR}")"
  case "${model_dir_abs}" in
    "${MODEL_ROOT_ABS}"/*)
      if [[ -e "${model_dir_abs}" ]]; then
        echo "Removing temporary model: ${model_dir_abs}"
        rm -rf -- "${model_dir_abs}"
      fi
      ;;
    *)
      echo "Refusing to remove path outside ${MODEL_ROOT_ABS}: ${model_dir_abs}" >&2
      return 1
      ;;
  esac
  CURRENT_MODEL_DIR=""
}

cleanup_on_exit() {
  local exit_code=$?
  trap - EXIT
  cleanup_model || true
  if [[ -n "${CURRENT_EVAL_TMP}" ]]; then
    rm -f -- "${CURRENT_EVAL_TMP}"
  fi
  rmdir "${MODEL_ROOT_ABS}" 2>/dev/null || true
  exit "${exit_code}"
}
trap cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

trace_dir() {
  case "$1" in
    program) echo "Program" ;;
    cot_program) echo "COT-program" ;;
    pal) echo "PAL" ;;
    cot_pal) echo "COT-PAL" ;;
    *) echo "Unknown trace '$1'. Use: program cot_program pal cot_pal." >&2; return 1 ;;
  esac
}

for trace in ${TRACE_LIST}; do
  data_trace="$(trace_dir "${trace}")"
  train_data="data/train/${DATASET}/${data_trace}"
  if [[ ! -f "${train_data}/train/train.parquet" ]]; then
    echo "Training data does not exist: ${train_data}/train/train.parquet" >&2
    exit 1
  fi
  if [[ ! -f "${TEST_PATH}" ]]; then
    echo "Test file does not exist: ${TEST_PATH}" >&2
    exit 1
  fi

  CURRENT_MODEL_DIR="${MODEL_ROOT}/${trace}"
  eval_output="${EVAL_ROOT}/${trace}.json"
  CURRENT_EVAL_TMP="${EVAL_ROOT}/.${trace}.${JOB_TAG}.json"

  echo "========== ${data_trace}: training =========="
  TRAIN_ARGS=(
    --dataset "${DATASET}"
    --dataset_name "${train_data}"
    --model "${BASE_MODEL}"
    --output "${CURRENT_MODEL_DIR}"
    --gpus "${GPUS}"
    --epochs "${EPOCHS}"
    --save_total_limit 1
  )
  [[ -n "${TRAIN_BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--batch_size "${TRAIN_BATCH_SIZE}")
  [[ -n "${GRAD_ACCUM:-}" ]] && TRAIN_ARGS+=(--gradient_accumulation_steps "${GRAD_ACCUM}")
  [[ -n "${GLOBAL_BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--global_batch_size "${GLOBAL_BATCH_SIZE}")
  [[ -n "${MAX_SEQ_LENGTH:-}" ]] && TRAIN_ARGS+=(--max_seq_length "${MAX_SEQ_LENGTH}")
  [[ -n "${LEARNING_RATE:-}" ]] && TRAIN_ARGS+=(--learning_rate "${LEARNING_RATE}")
  bash scripts/train_sft.sh "${TRAIN_ARGS[@]}"

  echo "========== ${data_trace}: greedy evaluation =========="
  EVAL_ARGS=(
    --dataset "${DATASET}"
    --model "${CURRENT_MODEL_DIR}"
    --test "${TEST_PATH}"
    --output "${CURRENT_EVAL_TMP}"
    --gpus "${GPUS}"
    --batch_size "${EVAL_BATCH_SIZE:-4}"
  )
  [[ -n "${IMAGE_ROOT:-}" ]] && EVAL_ARGS+=(--image_root "${IMAGE_ROOT}")
  bash scripts/eval_greedy.sh "${EVAL_ARGS[@]}"
  mv -- "${CURRENT_EVAL_TMP}" "${eval_output}"
  CURRENT_EVAL_TMP=""

  echo "Saved evaluation result: ${eval_output}"
  cleanup_model
done

rmdir "${MODEL_ROOT_ABS}" 2>/dev/null || true
echo "Completed traces: ${TRACE_LIST}"
echo "Evaluation results: ${EVAL_ROOT}"
