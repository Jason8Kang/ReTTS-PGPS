#!/usr/bin/env python3
"""Post-hoc self-consistency metrics from a top-N evaluation JSON."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


EPS = 5e-3


def is_close(answer: Any, ground_truth: Any) -> bool:
    try:
        return abs(float(answer) - float(ground_truth)) < EPS
    except Exception:
        return False


def compute_sc_accuracy(results: list[dict[str, Any]], topk: int) -> float:
    correct = 0
    for item in results:
        ground_truth = item["question"].get("ground_truth") or item["question"].get("answer")
        answers = item.get("extracted_answers_top_k", [])[:topk]
        valid_answers = [answer for answer in answers if answer is not None]
        if not valid_answers:
            continue
        voted_answer = Counter(valid_answers).most_common(1)[0][0]
        correct += int(is_close(voted_answer, ground_truth))
    return correct / max(1, len(results))


def parse_topks(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute post-hoc self-consistency accuracy for smaller top-K budgets.")
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--topks", default="1,4,8,12,16,20,24,28,32,36,40")
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data["results"]
    rows = []
    for topk in parse_topks(args.topks):
        if topk == 1 and "completion_accuracy" in data.get("accuracy", {}):
            acc = data["accuracy"]["completion_accuracy"]
            metric = "completion_accuracy"
        else:
            acc = compute_sc_accuracy(results, topk)
            metric = "self_consistency_accuracy"
        rows.append({"topk": topk, "metric": metric, "accuracy": acc})

    print("topK,Metric,Accuracy")
    for row in rows:
        print(f"top{row['topk']},{row['metric']},{row['accuracy']:.6f}")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({"input_json": args.input_json, "results": rows}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
