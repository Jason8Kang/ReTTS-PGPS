#!/usr/bin/env python3
"""Supervised fine-tuning for ReTTS-PGP MTS-All datasets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from retts_pgp.modeling import detect_model_family


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT Qwen-VL models on ReTTS-PGP MTS-All data.")
    parser.add_argument("--config", default=None, help="Optional YAML file containing SFT argument defaults.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--dataset_name", required=True, help="Local dataset path, HF name, or semicolon-separated list.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_train_split", default="train")
    parser.add_argument("--dataset_test_split", default="test")
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=10)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_strategy", default="epoch", choices=["no", "steps", "epoch"])
    parser.add_argument("--save_steps", type=int, default=400)
    parser.add_argument("--save_total_limit", type=int, default=10)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--report_to", default="none", help="Comma-separated reporting backends, or 'none'.")
    config_args, _ = parser.parse_known_args()
    if config_args.config:
        import yaml

        with open(config_args.config, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        if not isinstance(config, dict):
            parser.error(f"Config file must contain a YAML mapping: {config_args.config}")
        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(config) - valid_keys)
        if unknown_keys:
            parser.error(f"Unknown keys in {config_args.config}: {', '.join(unknown_keys)}")
        parser.set_defaults(**config)
    return parser.parse_args()


def import_training_deps():
    import torch
    from datasets import DatasetDict, concatenate_datasets, load_dataset, load_from_disk
    from qwen_vl_utils import process_vision_info
    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
        TrainerCallback,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    return {
        "torch": torch,
        "DatasetDict": DatasetDict,
        "concatenate_datasets": concatenate_datasets,
        "load_dataset": load_dataset,
        "load_from_disk": load_from_disk,
        "process_vision_info": process_vision_info,
        "AutoProcessor": AutoProcessor,
        "AutoTokenizer": AutoTokenizer,
        "Qwen2VLForConditionalGeneration": Qwen2VLForConditionalGeneration,
        "Qwen2_5_VLForConditionalGeneration": Qwen2_5_VLForConditionalGeneration,
        "Qwen3VLForConditionalGeneration": Qwen3VLForConditionalGeneration,
        "TrainerCallback": TrainerCallback,
        "set_seed": set_seed,
        "SFTConfig": SFTConfig,
        "SFTTrainer": SFTTrainer,
    }


def find_parquet_files(dataset_path: Path) -> dict[str, list[str]]:
    data_files: dict[str, list[str]] = {}
    for split_dir in dataset_path.iterdir() if dataset_path.exists() else []:
        if split_dir.is_dir():
            files = sorted(str(p) for p in split_dir.glob("*.parquet"))
            if files:
                data_files[split_dir.name] = files
    root_files = sorted(str(p) for p in dataset_path.glob("*.parquet"))
    if root_files and "train" not in data_files:
        data_files["train"] = root_files
    return data_files


def load_one_dataset(name: str, deps: dict[str, Any]):
    name = name.strip()
    path = Path(name)
    if path.exists():
        if (path / "dataset_info.json").exists() or (path / "state.json").exists():
            LOGGER.info("Loading dataset from disk: %s", name)
            return deps["load_from_disk"](name)

        data_files = find_parquet_files(path)
        if data_files:
            LOGGER.info("Loading local parquet dataset: %s", data_files)
            return deps["load_dataset"]("parquet", data_files=data_files)

    LOGGER.info("Loading dataset with datasets.load_dataset: %s", name)
    return deps["load_dataset"](name)


def merge_dataset_dicts(datasets: list[Any], deps: dict[str, Any]):
    all_splits = set()
    for dataset in datasets:
        all_splits.update(dataset.keys())
    merged = {}
    for split in sorted(all_splits):
        merged[split] = deps["concatenate_datasets"]([ds[split] for ds in datasets if split in ds])
    return deps["DatasetDict"](merged)


def load_mts_dataset(dataset_name: str, deps: dict[str, Any]):
    names = [item.strip() for item in dataset_name.split(";") if item.strip()]
    if not names:
        raise ValueError("--dataset_name must contain at least one dataset path or HF dataset name.")
    datasets = [load_one_dataset(name, deps) for name in names]
    return datasets[0] if len(datasets) == 1 else merge_dataset_dicts(datasets, deps)


def build_collator(processor, process_vision_info):
    def convert_example(example):
        system_prompt = example.get(
            "system",
            "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.",
        )
        problem = example.get("problem") or example.get("question")
        solution = example.get("solution") or example.get("answer")
        image = example.get("image") or example.get("image_path")
        if problem is None or solution is None or image is None:
            raise KeyError("Each training sample must contain problem/question, solution/answer, and image/image_path.")

        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": problem}, {"type": "image", "image": image}]},
                {"role": "assistant", "content": solution},
            ]
        }

    def collate_fn(examples):
        converted = [convert_example(example) for example in examples]
        texts = [
            processor.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=True)
            for example in converted
        ]
        image_inputs = []
        video_inputs = []
        for example in converted:
            imgs, vids = process_vision_info(example["messages"])
            image_inputs.append(imgs)
            video_inputs.append(vids)

        kwargs = {"text": texts, "images": image_inputs, "return_tensors": "pt", "padding": True}
        if any(v is not None and (not isinstance(v, (list, tuple)) or len(v) > 0) for v in video_inputs):
            kwargs["videos"] = video_inputs
        batch = processor(**kwargs)

        tokenizer = getattr(processor, "tokenizer", processor)
        labels = batch["input_ids"].clone()
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        image_token_ids = set()
        image_token = getattr(processor, "image_token", None)
        if image_token is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            token_id = tokenizer.convert_tokens_to_ids(image_token)
            if isinstance(token_id, int) and token_id >= 0:
                image_token_ids.add(token_id)
        if hasattr(processor, "image_token_id") and isinstance(processor.image_token_id, int):
            image_token_ids.add(processor.image_token_id)
        for image_token_id in image_token_ids:
            labels[labels == image_token_id] = -100

        batch["labels"] = labels
        return batch

    return collate_fn


def build_processor_checkpoint_callback(processor, trainer_callback_cls):
    class ProcessorCheckpointCallback(trainer_callback_cls):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                processor.save_pretrained(checkpoint_dir)
            return control

    return ProcessorCheckpointCallback()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    deps = import_training_deps()
    deps["set_seed"](args.seed)

    dataset = load_mts_dataset(args.dataset_name, deps)
    if args.dataset_train_split not in dataset:
        raise KeyError(f"Split '{args.dataset_train_split}' not found. Available splits: {list(dataset.keys())}")

    model_family = detect_model_family(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
    LOGGER.info("Detected model family: %s", model_family)
    processor = deps["AutoProcessor"].from_pretrained(
        args.model_name_or_path, trust_remote_code=args.trust_remote_code
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch = deps["torch"]
    torch_dtype = getattr(torch, args.torch_dtype) if args.torch_dtype != "auto" else "auto"
    model_kwargs = {
        "torch_dtype": torch_dtype,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": args.trust_remote_code,
        "use_cache": False if args.gradient_checkpointing else True,
    }
    model_cls = {
        "qwen2_vl": deps["Qwen2VLForConditionalGeneration"],
        "qwen2_5_vl": deps["Qwen2_5_VLForConditionalGeneration"],
        "qwen3_vl": deps["Qwen3VLForConditionalGeneration"],
    }[model_family]
    if model_family == "qwen3_vl":
        model_kwargs.pop("use_cache", None)
    model = model_cls.from_pretrained(args.model_name_or_path, **model_kwargs)

    report_to = [] if args.report_to == "none" else [x.strip() for x in args.report_to.split(",") if x.strip()]
    training_args = deps["SFTConfig"](
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        packing=args.packing,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=report_to,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        eval_strategy="no",
        save_only_model=True,
        seed=args.seed,
    )

    trainer = deps["SFTTrainer"](
        model=model,
        args=training_args,
        train_dataset=dataset[args.dataset_train_split],
        eval_dataset=dataset[args.dataset_test_split] if args.dataset_test_split in dataset else None,
        processing_class=tokenizer,
        data_collator=build_collator(processor, deps["process_vision_info"]),
        callbacks=[build_processor_checkpoint_callback(processor, deps["TrainerCallback"])],
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    LOGGER.info("Model and processor saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
