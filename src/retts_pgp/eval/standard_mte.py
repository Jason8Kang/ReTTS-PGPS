#!/usr/bin/env python3
"""Standard fixed-budget Multi-Trace Ensemble."""

from __future__ import annotations

import argparse
import json
from collections import Counter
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


def build_result_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["prob_id"]): item for item in data["results"]}


def run_standard_mte(model_maps, fallback_map, k_value: int):
    total_correct = 0
    voting_cases = 0
    voting_correct = 0
    tie_break_cases = 0
    tie_break_correct = 0
    details = []

    for prob_id, fallback_result in fallback_map.items():
        ground_truth = fallback_result["question"].get("ground_truth") or fallback_result["question"].get("answer")
        tie_break_answers = get_top_k_answers(fallback_result, 1)
        tie_break_answer = tie_break_answers[0] if tie_break_answers else None

        pooled_answers = []
        for model_map in model_maps:
            pooled_answers.extend(get_top_k_answers(model_map.get(prob_id), k_value))
        pooled_answers = [answer for answer in pooled_answers if answer is not None]

        used_tie_break = False
        voted_answer = None
        if pooled_answers:
            counts = Counter(pooled_answers)
            max_votes = counts.most_common(1)[0][1]
            top_answers = [answer for answer, count in counts.items() if count == max_votes]
            if len(top_answers) == 1:
                voted_answer = top_answers[0]
            else:
                voted_answer = tie_break_answer
                used_tie_break = True
        else:
            voted_answer = tie_break_answer
            used_tie_break = True

        correct = is_close(voted_answer, ground_truth)
        total_correct += int(correct)
        if used_tie_break:
            tie_break_cases += 1
            tie_break_correct += int(correct)
        else:
            voting_cases += 1
            voting_correct += int(correct)
        details.append(
            {
                "prob_id": prob_id,
                "voted_answer": voted_answer,
                "used_tie_break": used_tie_break,
                "is_correct": correct,
            }
        )

    total = max(1, len(fallback_map))
    return {
        "summary": {
            "k_value_used": k_value,
            "final_accuracy": total_correct / total,
            "voting_only_accuracy": voting_correct / voting_cases if voting_cases else 0.0,
            "tie_break_accuracy": tie_break_correct / tie_break_cases if tie_break_cases else 0.0,
            "num_samples": len(fallback_map),
            "voting_cases": voting_cases,
            "tie_break_cases": tie_break_cases,
        },
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standard MTE over semicolon-separated evaluation JSON files.")
    parser.add_argument("--model_files", required=True)
    parser.add_argument("--cot_pal_file", required=True, help="CoT-PAL result file used for fixed tie-breaking.")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("-k", "--k_value", type=int, default=10)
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
    output = run_standard_mte(model_maps, fallback_map, args.k_value)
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
