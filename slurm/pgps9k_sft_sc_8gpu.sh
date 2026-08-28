#!/usr/bin/env bash
#SBATCH --job-name=retts-pgps9k-sft-sc
#SBATCH --partition=gpua800
#SBATCH --qos=8a800
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs outputs/model/pgps9k outputs/eval/pgps9k

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EPOCHS="${EPOCHS:-10}"
SC_TOPK="${SC_TOPK:-40}"

TRAIN_ARGS=(
  --dataset pgps9k
  --model "${BASE_MODEL}"
  --output outputs/model/pgps9k/sft
  --gpus "${GPUS}"
  --epochs "${EPOCHS}"
)
[[ -n "${BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--batch_size "${BATCH_SIZE}")
[[ -n "${GRAD_ACCUM:-}" ]] && TRAIN_ARGS+=(--gradient_accumulation_steps "${GRAD_ACCUM}")
[[ -n "${GLOBAL_BATCH_SIZE:-}" ]] && TRAIN_ARGS+=(--global_batch_size "${GLOBAL_BATCH_SIZE}")
bash scripts/train_sft.sh "${TRAIN_ARGS[@]}"

MODEL_PATH="outputs/model/pgps9k/sft"

bash scripts/eval_greedy.sh \
  --dataset pgps9k \
  --model "${MODEL_PATH}" \
  --output outputs/eval/pgps9k/greedy.json \
  --gpus "${GPUS}" \
  --batch_size "${GREEDY_BATCH_SIZE:-4}"

bash scripts/eval_self_consistency.sh \
  --dataset pgps9k \
  --model "${MODEL_PATH}" \
  --output "outputs/eval/pgps9k/self_consistency_beam_search_top${SC_TOPK}.json" \
  --gpus "${GPUS}" \
  --batch_size "${SC_BATCH_SIZE:-5}" \
  --num_return_sequences "${SC_TOPK}" \
  --sampling_type beam_search

python src/retts_pgp/eval/postprocess_sc.py \
  --input_json "outputs/eval/pgps9k/self_consistency_beam_search_top${SC_TOPK}.json"
