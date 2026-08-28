#!/usr/bin/env python3
"""Consensus-Guided Multi-Trace Ensemble."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EPS = 5e-3


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_top_k_answers(result: dict[str, Any] | None, k_value: int) -> list[Any]:
    if not result:
        return []
    return result.get("extracted_answers_top_k", [])[:k_value]


def is_close(answer: Any, ground_truth: Any, tolerance: float = EPS) -> bool:
    try:
        return abs(float(answer) - float(ground_truth)) < tolerance
    except Exception:
        return False


def unique_mode(answers: list[Any]) -> Any:
    valid = [answer for answer in answers if answer is not None]
    if not valid:
        return None
    counts = Counter(valid)
    max_count = counts.most_common(1)[0][1]
    top_answers = [answer for answer, count in counts.items() if count == max_count]
    return top_answers[0] if len(top_answers) == 1 else None


def build_result_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["prob_id"]): item for item in data["results"]}


def run_cg_mte(model_maps, fallback_map, max_depth: int):
    num_traces = len(model_maps)
    total_correct = 0
    total_samples = 0
    sample_cost_sum = 0
    vote_cases = defaultdict(int)
    vote_correct = defaultdict(int)
    tie_break_cases = 0
    tie_break_correct = 0
    details = []

    for prob_id, fallback_result in fallback_map.items():
        ground_truth = fallback_result["question"].get("ground_truth") or fallback_result["question"].get("answer")
        selected_answer = None
        decided_depth = max_depth
        used_tie_break = False

        for depth in range(1, max_depth + 1):
            pooled_answers = []
            for model_map in model_maps:
                pooled_answers.extend(get_top_k_answers(model_map.get(prob_id), depth))
            selected_answer = unique_mode(pooled_answers)
            if selected_answer is not None:
                decided_depth = depth
                vote_cases[depth] += 1
                break

        if selected_answer is None:
            used_tie_break = True
            tie_break_cases += 1
            top1 = get_top_k_answers(fallback_result, 1)
            selected_answer = top1[0] if top1 else None

        correct = is_close(selected_answer, ground_truth)
        total_correct += int(correct)
        if used_tie_break:
            tie_break_correct += int(correct)
        else:
            vote_correct[decided_depth] += int(correct)

        sample_cost = decided_depth * num_traces
        sample_cost_sum += sample_cost
        total_samples += 1
        details.append(
            {
                "prob_id": prob_id,
                "decided_depth": decided_depth,
                "sample_number": sample_cost,
                "used_tie_break": used_tie_break,
                "selected_answer": selected_answer,
                "is_correct": correct,
            }
        )

    total = max(1, total_samples)
    voting_cases = sum(vote_cases.values())
    voting_correct = sum(vote_correct.values())
    return {
        "summary": {
            "max_depth": max_depth,
            "final_accuracy": total_correct / total,
            "voting_only_accuracy": voting_correct / voting_cases if voting_cases else 0.0,
            "tie_break_accuracy": tie_break_correct / tie_break_cases if tie_break_cases else 0.0,
            "avg_sample_number": sample_cost_sum / total,
            "num_samples": total_samples,
            "tie_break_cases": tie_break_cases,
            "vote_cases": dict(vote_cases),
            "vote_correct": dict(vote_correct),
        },
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CG-MTE over semicolon-separated trace evaluation JSON files.")
    parser.add_argument("--model_files", required=True)
    parser.add_argument("--cot_pal_file", required=True, help="CoT-PAL result file used for fixed fallback.")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--k_value", type=int, default=10)
    args = parser.parse_args()

    files = [item.strip() for item in args.model_files.split(";") if item.strip()]
    loaded = []
    for path in files:
        data = load_json(path)
        acc = data.get("accuracy", {}).get("completion_accuracy", 0.0)
        loaded.append({"path": path, "data": data, "acc": acc})
    if not loaded:
        raise ValueError("No model files were provided.")

    cot_pal_path = Path(args.cot_pal_file).resolve()
    fallback_items = [item for item in loaded if Path(item["path"]).resolve() == cot_pal_path]
    if len(fallback_items) != 1:
        raise ValueError("--cot_pal_file must identify exactly one file included in --model_files.")

    model_maps = [build_result_map(item["data"]) for item in loaded]
    fallback_map = build_result_map(fallback_items[0]["data"])
    output = run_cg_mte(model_maps, fallback_map, args.k_value)
    output["model_files"] = [{"path": item["path"], "completion_accuracy": item["acc"]} for item in loaded]
    output["fallback_rule"] = {
        "trace_type": "COT-PAL",
        "path": fallback_items[0]["path"],
        "selection": "fixed_without_test_label_selection",
    }

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
