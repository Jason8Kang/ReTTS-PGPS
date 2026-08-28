#!/usr/bin/env python3
"""Create instruction-conditioned training data for multi-trace inference."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_DATASETS = ("pgps9k", "geometry3k", "geoqa")
REQUIRED_COLUMNS = {"prob_id", "image", "problem", "solution"}
DEFAULT_INSTRUCTION_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mte_trace_instructions.tsv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append trace-specific instructions to MTS-All training questions."
    )
    parser.add_argument("--data_dir", default="data", help="Root containing train/<dataset>/<trace>.")
    parser.add_argument("--output_dir", default="instructions_data")
    parser.add_argument("--instruction_config", default=str(DEFAULT_INSTRUCTION_CONFIG))
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated subset of pgps9k, geometry3k, and geoqa.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check_only", action="store_true")
    return parser.parse_args()


def load_trace_instructions(path: Path) -> list[tuple[str, str, str]]:
    records = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for line_number, row in enumerate(csv.reader(file, delimiter="\t"), start=1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 3 or not all(value.strip() for value in row):
                raise ValueError(f"Expected label, trace, and instruction in {path}:{line_number}")
            records.append(tuple(value.strip() for value in row))
    labels = [record[0] for record in records]
    traces = [record[1] for record in records]
    if len(records) != 4 or len(set(labels)) != 4 or len(set(traces)) != 4:
        raise ValueError(f"Instruction config must define four unique labels and traces: {path}")
    return records


def parquet_path(root: Path, dataset: str, trace: str) -> Path:
    return root / "train" / dataset / trace / "train" / "train.parquet"


def append_instruction(problem: str, instruction: str) -> str:
    return f"{problem.rstrip()} {instruction}"


def validate_source(table: pa.Table, source: Path) -> None:
    missing = REQUIRED_COLUMNS - set(table.column_names)
    if missing:
        raise ValueError(f"Missing columns in {source}: {', '.join(sorted(missing))}")
    if table.num_rows == 0:
        raise ValueError(f"Training parquet is empty: {source}")


def validate_output(path: Path, instruction: str, expected_rows: int | None = None) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Generated training parquet does not exist: {path}")
    table = pq.read_table(path, columns=["problem"])
    if expected_rows is not None and table.num_rows != expected_rows:
        raise ValueError(f"Row count mismatch in {path}: {table.num_rows} != {expected_rows}")
    for row_number, problem in enumerate(table.column("problem").to_pylist(), start=1):
        if not isinstance(problem, str) or not problem.endswith(instruction):
            raise ValueError(f"Instruction mismatch in {path}, row {row_number}")
    return table.num_rows


def write_conditioned_parquet(source: Path, target: Path, instruction: str) -> int:
    table = pq.read_table(source)
    validate_source(table, source)
    problem_index = table.schema.get_field_index("problem")
    problem_field = table.schema.field(problem_index)
    problems = table.column(problem_index).to_pylist()
    conditioned = pa.array(
        [append_instruction(problem, instruction) for problem in problems],
        type=problem_field.type,
    )
    output = table.set_column(problem_index, problem_field, conditioned)

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".parquet", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        pq.write_table(output, temporary_path, compression="zstd")
        os.replace(temporary_path, target)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output.num_rows


def process_trace(
    data_dir: Path,
    output_dir: Path,
    dataset: str,
    trace: str,
    instruction: str,
    overwrite: bool,
    check_only: bool,
) -> dict[str, object]:
    source = parquet_path(data_dir, dataset, trace)
    target = parquet_path(output_dir, dataset, trace)
    if not source.is_file():
        raise FileNotFoundError(f"Source training parquet does not exist: {source}")

    source_rows = pq.read_metadata(source).num_rows
    action = "validated"
    if check_only:
        rows = validate_output(target, instruction, source_rows)
    elif target.is_file() and not overwrite and target.stat().st_mtime >= source.stat().st_mtime:
        rows = validate_output(target, instruction, source_rows)
        action = "reused"
    else:
        rows = write_conditioned_parquet(source, target, instruction)
        validate_output(target, instruction, source_rows)
        action = "generated"

    print(f"{dataset}/{trace}: {action} {rows} rows -> {target}")
    return {
        "trace": trace,
        "instruction": instruction,
        "rows": rows,
        "source": str(source.relative_to(data_dir)),
        "output": str(target.relative_to(output_dir)),
    }


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    trace_instructions = load_trace_instructions(Path(args.instruction_config).resolve())
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = sorted(set(datasets) - set(DEFAULT_DATASETS))
    if not datasets or unknown:
        raise ValueError(f"Unsupported --datasets value(s): {', '.join(unknown) or '(empty)'}")

    total_rows = 0
    for dataset in datasets:
        records = []
        for label, trace, instruction in trace_instructions:
            record = process_trace(
                data_dir,
                output_dir,
                dataset,
                trace,
                instruction,
                args.overwrite,
                args.check_only,
            )
            record["label"] = label
            records.append(record)
            total_rows += int(record["rows"])

        if not args.check_only:
            manifest_path = output_dir / "train" / dataset / "mte_manifest.json"
            manifest = {
                "dataset": dataset,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "traces": records,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    action = "Validated" if args.check_only else "Prepared"
    print(f"{action} {total_rows} instruction-conditioned rows for {len(datasets)} dataset(s).")


if __name__ == "__main__":
    main()
