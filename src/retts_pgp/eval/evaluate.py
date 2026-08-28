#!/usr/bin/env python3
"""Unified inference and evaluation for ReTTS-PGP."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from retts_pgp.modeling import detect_model_family


EPS = 5e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Qwen-VL checkpoint on ReTTS-PGP JSONL tests.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--prompt_path", required=True, help="JSONL test file.")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--sampling_type", default="greedy", choices=["greedy", "beam_search", "sampling"])
    parser.add_argument("--eval_type", default="auto", choices=["auto", "program_solution", "pot", "direct"])
    parser.add_argument("--gpu_ids", default=None, help="Comma-separated GPU ids. Defaults to all visible GPUs.")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--trace_instruction", default=None, help="Optional suffix appended to every question.")
    parser.add_argument("--image_root", default=None, help="Optional root for resolving test image paths.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_image_path(image_path: Any, prompt_path: str, image_root: str | None = None) -> Any:
    if not isinstance(image_path, str) or image_path.startswith(("http://", "https://", "data:")):
        return image_path

    original = Path(image_path)
    candidates = [original]
    if image_root:
        root = Path(image_root)
        candidates.extend([root / image_path, root / original.name])
    prompt_dir = Path(prompt_path).resolve().parent
    candidates.extend([prompt_dir / image_path, prompt_dir / "images" / original.name])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"Test image not found: {image_path}. Add images beside the JSONL under images/, "
        "or pass --image_root."
    )


def build_messages(
    rows: list[dict[str, Any]],
    prompt_path: str,
    trace_instruction: str | None = None,
    image_root: str | None = None,
) -> list[list[dict[str, Any]]]:
    messages = []
    for row in rows:
        question = row.get("question") or row.get("problem")
        if trace_instruction:
            question = f"{question} {trace_instruction}"
        image_path = row.get("image_path") or row.get("image")
        if question is None or image_path is None:
            raise KeyError("Every test row must contain question/problem and image_path/image.")
        image_path = resolve_image_path(image_path, prompt_path, image_root)
        messages.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": question},
                    ],
                }
            ]
        )
    return messages


def init_model(model_path: str, gpu_id: int):
    import torch
    from transformers import (
        AutoProcessor,
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
    )

    model_family = detect_model_family(model_path)
    model_cls = {
        "qwen2_vl": Qwen2VLForConditionalGeneration,
        "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
        "qwen3_vl": Qwen3VLForConditionalGeneration,
    }[model_family]
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=f"cuda:{gpu_id}",
    )
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True, trust_remote_code=False)
    if model_family in {"qwen2_5_vl", "qwen3_vl"} and hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    return model, processor


def generate_batch(
    batch_messages: list[list[dict[str, Any]]],
    model,
    processor,
    num_return_sequences: int,
    sampling_type: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[str]:
    from qwen_vl_utils import process_vision_info

    texts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch_messages]
    image_inputs, video_inputs = process_vision_info(batch_messages)
    inputs = processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    if sampling_type == "sampling":
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=num_return_sequences,
            use_cache=True,
        )
    elif sampling_type == "beam_search":
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_return_sequences,
            num_return_sequences=num_return_sequences,
            use_cache=True,
        )
    else:
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        num_return_sequences = 1

    input_ids_repeated = inputs.input_ids.repeat_interleave(num_return_sequences, dim=0)
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(input_ids_repeated, generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def infer_on_single_gpu(
    model_path: str,
    gpu_id: int,
    chunk: list[list[dict[str, Any]]],
    batch_size: int,
    num_return_sequences: int,
    sampling_type: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    results,
) -> None:
    import tqdm

    model, processor = init_model(model_path, gpu_id)
    grouped_outputs = []
    for start in tqdm.trange(0, len(chunk), batch_size, desc=f"GPU {gpu_id}", position=gpu_id, leave=False):
        batch = chunk[start : start + batch_size]
        flat_outputs = generate_batch(
            batch,
            model,
            processor,
            num_return_sequences,
            sampling_type,
            max_new_tokens,
            temperature,
            top_p,
        )
        effective_n = 1 if sampling_type == "greedy" else num_return_sequences
        grouped_outputs.extend(
            [
                [item.strip("None").strip() for item in flat_outputs[i : i + effective_n]]
                for i in range(0, len(flat_outputs), effective_n)
            ]
        )
    results[gpu_id] = grouped_outputs


def get_gpu_ids(gpu_ids: str | None) -> list[int]:
    if gpu_ids:
        return [int(x.strip()) for x in gpu_ids.split(",") if x.strip()]
    import torch

    return list(range(torch.cuda.device_count()))


def multi_gpu_inference(args: argparse.Namespace, messages: list[list[dict[str, Any]]]) -> list[list[str]]:
    import torch
    from torch.multiprocessing import Manager, Process, set_start_method

    gpu_ids = get_gpu_ids(args.gpu_ids)
    if not gpu_ids:
        raise RuntimeError("No CUDA device found. Set --gpu_ids or CUDA_VISIBLE_DEVICES.")
    set_start_method("spawn", force=True)

    manager = Manager()
    result_map = manager.dict()
    chunk_size = max(1, len(messages) // len(gpu_ids))
    processes = []
    for index, gpu_id in enumerate(gpu_ids):
        start = index * chunk_size
        end = (index + 1) * chunk_size if index != len(gpu_ids) - 1 else len(messages)
        process = Process(
            target=infer_on_single_gpu,
            args=(
                args.model_path,
                gpu_id,
                messages[start:end],
                args.batch_size,
                args.num_return_sequences,
                args.sampling_type,
                args.max_new_tokens,
                args.temperature,
                args.top_p,
                result_map,
            ),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Inference process failed with exit code {process.exitcode}.")

    outputs = []
    for gpu_id in gpu_ids:
        outputs.extend(result_map[gpu_id])
    torch.cuda.empty_cache()
    return outputs


def extract_code(text: str) -> str:
    match = re.search(r"Solve the (problem|probelm): (.*)\.$", text, re.DOTALL)
    if match:
        return match.group(2).strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def program_solution_worker(code: str):
    from retts_pgp.utils.operators import normalize_exp, result_compute

    try:
        tokens = normalize_exp([value for value in code.split()])
        return True, "", float(result_compute(exp_tokens=tokens))
    except Exception as exc:
        return False, str(exc), None


def auto_dispatch_worker(code: str):
    code = extract_code(code)
    try:
        if "from sympy import" in code or "import sympy" in code:
            from retts_pgp.utils.verifier_v1 import execute_code_in_worker

            return execute_code_in_worker(code)
        if " Get " in code or code.startswith("Get "):
            return program_solution_worker(code)
        return parse_direct_answer(code)
    except Exception as exc:
        return False, f"Worker exception: {exc}", None


def parse_direct_answer(text: str):
    from math_verify import parse

    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    candidate = answer_match.group(1).strip() if answer_match else text
    try:
        parsed = parse(candidate)
        if parsed:
            return True, "", float(parsed[0])
    except Exception:
        pass
    number_matches = re.findall(r"[-+]?\d*\.?\d+", candidate)
    if number_matches:
        return True, "", float(number_matches[-1])
    return False, "No numeric answer found.", None


def execute_predictions(all_predictions: list[list[str]], timeout: int = 15) -> list[list[tuple[bool, str, Any]]]:
    import tqdm
    from concurrent.futures import TimeoutError as PebbleTimeoutError
    from pebble import ProcessPool

    tasks = [(i, j, pred) for i, preds in enumerate(all_predictions) for j, pred in enumerate(preds)]
    outputs = [[] for _ in all_predictions]
    if not tasks:
        return outputs

    with ProcessPool(max_workers=min(32, os.cpu_count() or 1)) as pool:
        future = pool.map(auto_dispatch_worker, [task[2] for task in tasks], timeout=timeout)
        iterator = future.result()
        flat_results = []
        for _ in tqdm.trange(len(tasks), desc="Executing predictions"):
            try:
                flat_results.append(next(iterator))
            except PebbleTimeoutError:
                flat_results.append((False, f"Execution timed out after {timeout}s", None))
            except StopIteration:
                break
            except Exception as exc:
                flat_results.append((False, f"Execution failed: {exc}", None))

    for task, result in zip(tasks, flat_results):
        outputs[task[0]].append(result)
    return outputs


def is_close(answer: Any, ground_truth: Any, tolerance: float = EPS) -> bool:
    try:
        return abs(float(answer) - float(ground_truth)) < tolerance
    except Exception:
        return False


def majority_answer(answers: list[Any]) -> Any:
    valid = [answer for answer in answers if answer is not None]
    if not valid:
        return None
    return Counter(valid).most_common(1)[0][0]


def compute_metrics(rows: list[dict[str, Any]], predictions: list[list[str]], execution_results) -> dict[str, Any]:
    completion_correct = 0
    topk_correct = 0
    choice_correct = 0
    sc_correct = 0
    stats = defaultdict(lambda: defaultdict(int))
    final_rows = []

    for index, (row, preds, execs) in enumerate(zip(rows, predictions, execution_results)):
        ground_truth = row.get("ground_truth") or row.get("answer")
        choices = row.get("choices") or []
        answers = [result[2] if result and result[0] else None for result in execs]

        first_answer = answers[0] if answers else None
        completion_ok = is_close(first_answer, ground_truth)
        topk_ok = any(is_close(answer, ground_truth) for answer in answers if answer is not None)
        sc_answer = majority_answer(answers)
        sc_ok = is_close(sc_answer, ground_truth)

        choice_ok = False
        if choices:
            choice_found = False
            for answer in answers:
                if answer is None:
                    continue
                if any(is_close(answer, choice, tolerance=5e-2) for choice in choices):
                    choice_found = True
                    choice_ok = is_close(answer, ground_truth)
                    break
            if not choice_found:
                choice_ok = is_close(random.choice(choices), ground_truth, tolerance=5e-2)

        completion_correct += int(completion_ok)
        topk_correct += int(topk_ok)
        choice_correct += int(choice_ok)
        sc_correct += int(sc_ok)

        dataset_name = row.get("dataset_name", "all")
        stats[dataset_name]["right" if completion_ok else "wrong"] += 1

        final_rows.append(
            {
                "prob_id": row.get("prob_id", f"item_{index}"),
                "question": row,
                "predictions": preds,
                "model_output": preds[0] if preds else "",
                "extracted_answers_top_k": answers,
                "most_frequent_ans": sc_answer,
                "completion_correct": completion_ok,
                "topk_correct": topk_ok,
                "choice_correct": choice_ok,
                "self_consistency_correct": sc_ok,
            }
        )

    total = max(1, len(rows))
    for dataset_name in stats:
        total_ds = stats[dataset_name]["right"] + stats[dataset_name]["wrong"]
        stats[dataset_name]["accuracy"] = f"{stats[dataset_name]['right'] / total_ds * 100:.2f}%"

    return {
        "accuracy": {
            "completion_accuracy": completion_correct / total,
            "choice_accuracy": choice_correct / total,
            "topk_accuracy": topk_correct / total,
            "self_consistency_accuracy": sc_correct / total,
            "by_dataset": stats,
        },
        "results": final_rows,
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    rows = load_jsonl(args.prompt_path)
    messages = build_messages(rows, args.prompt_path, args.trace_instruction, args.image_root)
    predictions = multi_gpu_inference(args, messages)
    execution_results = execute_predictions(predictions)
    output = compute_metrics(rows, predictions, execution_results)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(json.dumps(output["accuracy"], indent=2, ensure_ascii=False))
    print(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()
