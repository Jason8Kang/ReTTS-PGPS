# ReTTS-PGP

This repository contains the reproduction code for the EMNLP 2026 paper
[*Reactivating Test-Time Scaling for Plane Geometry Problem Solving*](https://arxiv.org/abs/2608.30156)
([PDF](https://arxiv.org/pdf/2608.30156)).

![ReTTS-PGP inference framework](assets/Inference_framework.png)

The associated PGPS9K-All, Geometry3K-All, and GeoQA-All datasets are available
from [MTS-All](https://huggingface.co/datasets/kxiaoqiangrexian/MTS-All). The code
supports SFT, greedy and self-consistency evaluation, Standard Multi-Trace
Ensemble (Standard MTE), and Consensus-Guided Multi-Trace Ensemble (CG-MTE).

Model checkpoints are not released. Train them using the workflows below. The
code supports Qwen2-VL-2B-Instruct, Qwen2.5-VL-3B-Instruct, and
Qwen3-VL-8B-Instruct.

## Quick Start

### Installation

```bash
conda create -n retts-pgp python=3.10 -y
conda activate retts-pgp
pip install -r requirements.txt
pip install -e .
```

### Data

```bash
hf download kxiaoqiangrexian/MTS-All --repo-type dataset --local-dir data
```

### Reproduce with Slurm

The following eight-GPU jobs reproduce the three PGPS9K workflows. Adjust the
Slurm partition and QoS directives for the target cluster before submission.

```bash
# Unified-model SFT, greedy evaluation, SC@40, and SC post-processing.
sbatch slurm/pgps9k_sft_sc_8gpu.sh

# Instruction-conditioned training, four-trace inference, Standard MTE,
# and CG-MTE.
sbatch slurm/pgps9k_mte_8gpu.sh

# Four separate single-trace training and greedy-evaluation runs.
sbatch slurm/pgps9k_single_trace_8gpu.sh
```

Models are written under `outputs/model/pgps9k/` and evaluation results under
`outputs/eval/pgps9k/`. The single-trace workflow removes each temporary model
after evaluation to reduce disk usage.

## Data Layout

```text
data/
  train/
    pgps9k/
      Program/train/train.parquet
      COT-program/train/train.parquet
      PAL/train/train.parquet
      COT-PAL/train/train.parquet
    geometry3k/
      Program/train/train.parquet
      COT-program/train/train.parquet
      PAL/train/train.parquet
      COT-PAL/train/train.parquet
    geoqa/
      Program/train/train.parquet
      COT-program/train/train.parquet
      PAL/train/train.parquet
      COT-PAL/train/train.parquet
  test/
    pgps9k/test.jsonl
    pgps9k/images/...
    geometry3k/test.jsonl
    geometry3k/images/...
    geoqa/test.jsonl
    geoqa/images/...
```

Training uses parquet files. Evaluation uses JSONL files and resolves relative
`image_path` values from `data/test/<dataset>/`. Use `--image_root` to supply a
different image directory.

## Training Configurations

Training defaults to eight GPUs. All configurations use a maximum sequence
length of 1,024, 10 epochs, cosine learning-rate scheduling, 10% warmup, and
checkpointing after each epoch.

| Model | Config | Per-device batch | Accumulation | Effective batch (8 GPUs) | Learning rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2-VL-2B-Instruct | `configs/qwen2_vl_2b_sft.yaml` | 8 | 4 | 256 | `2e-5` |
| Qwen2.5-VL-3B-Instruct | `configs/qwen2_5_vl_3b_sft.yaml` | 6 | 4 | 192 | `2e-5` |
| Qwen3-VL-8B-Instruct | `configs/qwen3_vl_8b_sft.yaml` | 4 | 2 | 64 | `5e-6` |

The model name selects the corresponding configuration automatically.

## Unified Model Training

`scripts/train_sft.sh` combines Program, CoT-Program, PAL, and CoT-PAL training
data for the selected dataset and trains one unified model.

```bash
bash scripts/train_sft.sh \
  --dataset pgps9k \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output outputs/model/pgps9k/sft
```

Set `--dataset` to `geometry3k` or `geoqa` for the other datasets.

## Unified Model Evaluation

`scripts/eval_greedy.sh` performs deterministic greedy decoding:

```bash
bash scripts/eval_greedy.sh \
  --dataset pgps9k \
  --model outputs/model/pgps9k/sft \
  --output outputs/eval/pgps9k/greedy.json
```

`scripts/eval_self_consistency.sh` generates multiple candidates. The following
command uses beam search, while `postprocess_sc.py` evaluates multiple SC
budgets from the top-40 results:

```bash
bash scripts/eval_self_consistency.sh \
  --dataset pgps9k \
  --model outputs/model/pgps9k/sft \
  --output outputs/eval/pgps9k/beam_search_top40.json \
  --num_return_sequences 40 \
  --sampling_type beam_search

python src/retts_pgp/eval/postprocess_sc.py \
  --input_json outputs/eval/pgps9k/beam_search_top40.json \
  --topks 1,4,8,12,16,20,24,28,32,36,40
```

Temperature sampling uses `temperature=0.9` and `top_p=0.9`:

```bash
bash scripts/eval_self_consistency.sh \
  --dataset pgps9k \
  --model outputs/model/pgps9k/sft \
  --output outputs/eval/pgps9k/sampling_top40.json \
  --num_return_sequences 40 \
  --sampling_type sampling \
  --temperature 0.9 \
  --top_p 0.9
```

## Standard MTE and CG-MTE

MTE requires an instruction-conditioned unified model. The same trace
instructions must be appended during both training and inference; they are
defined in `configs/mte_trace_instructions.tsv`.

`prepare_mte_training_data.py` creates the instruction-conditioned parquet files:

```bash
python scripts/prepare_mte_training_data.py \
  --data_dir data \
  --output_dir instructions_data \
  --datasets pgps9k
```

`train_mte_sft.sh` trains the instruction-conditioned unified model:

```bash
bash scripts/train_mte_sft.sh \
  --dataset pgps9k \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output outputs/model/pgps9k/mte_sft
```

`run_mte_generation.sh` generates Program, PAL, CoT-Program, and CoT-PAL
results, then runs both Standard MTE and CG-MTE:

```bash
bash scripts/run_mte_generation.sh \
  --dataset pgps9k \
  --model outputs/model/pgps9k/mte_sft \
  --out_dir outputs/eval/pgps9k/mte \
  --depth 10
```

## Single-Trace Training and Evaluation

`slurm/pgps9k_single_trace_8gpu.sh` independently trains and greedily evaluates
Program, CoT-Program, PAL, and CoT-PAL models. The four result files are saved to
`outputs/eval/pgps9k/single_trace/`; model checkpoints are deleted after each
trace finishes.

```bash
sbatch slurm/pgps9k_single_trace_8gpu.sh
```

## Acknowledgments

We thank the authors of [GeoQA](https://github.com/chen-judge/GeoQA),
[Geometry3K](https://github.com/mingliangzhang2018/PGPS), and
[PGPS9K](https://github.com/mingliangzhang2018/PGPS) for creating and publicly
releasing the original benchmarks on which MTS-All is based.

## Citation

```bibtex
@misc{kang2026reactivating,
  title         = {Reactivating Test-Time Scaling for Plane Geometry Problem Solving},
  author        = {Kang, Xiaoqiang and Wu, Shengen and Ning, Maizhen and Jin, Xiaobo and Huang, Kaizhu and Yue, Yutao and Huang, Xiaowei and Wang, Qiufeng},
  year          = {2026},
  eprint        = {2608.30156},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2608.30156}
}
```

## License

This project is released under the Apache License 2.0.
