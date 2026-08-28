#!/usr/bin/env bash
#SBATCH --job-name=retts-pgps9k-mte
#SBATCH --partition=gpua800
#SBATCH --qos=8a800
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs instructions_data outputs/model/pgps9k outputs/eval/pgps9k

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
MODEL_OUTPUT="${MODEL_OUTPUT:-outputs/model/pgps9k/mte_sft}"
MODEL_PATH="${MODEL_PATH:-}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EPOCHS="${EPOCHS:-10}"
DEPTH="${DEPTH:-10}"

if [[ -z "${MODEL_PATH}" ]]; then
  TRAIN_ARGS=(
    --dataset pgps9k
    --data_dir data
    --instructions_data_dir instructions_data
    --model "${BASE_MODEL}"
    --output "${MODEL_OUTPUT}"
    --gpus "${GPUS}"
    --epochs "${EPOCHS}"
  )
  [[ -n "${TRAIN_BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--batch_size "${TRAIN_BATCH_SIZE}")
  [[ -n "${GRAD_ACCUM:-}" ]] && TRAIN_ARGS+=(--gradient_accumulation_steps "${GRAD_ACCUM}")
  [[ -n "${GLOBAL_BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--global_batch_size "${GLOBAL_BATCH_SIZE}")
  [[ "${OVERWRITE_DATA:-0}" == "1" ]] && TRAIN_ARGS+=(--overwrite_data)
  bash scripts/train_mte_sft.sh "${TRAIN_ARGS[@]}"
  MODEL_PATH="${MODEL_OUTPUT}"
fi

bash scripts/run_mte_generation.sh \
  --dataset pgps9k \
  --model "${MODEL_PATH}" \
  --out_dir outputs/eval/pgps9k/mte \
  --gpus "${GPUS}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --depth "${DEPTH}"
