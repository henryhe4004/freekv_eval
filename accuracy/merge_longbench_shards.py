#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input directories that contain LongBench jsonl files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for merged jsonl files.",
    )
    parser.add_argument(
        "--prefer",
        choices=("first", "last"),
        default="first",
        help="Keep the first or last record when the same sample index appears multiple times.",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> int:
    args = parse_args()
    input_dirs = [Path(p).resolve() for p in args.inputs]
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task_to_files: dict[str, list[Path]] = {}
    for input_dir in input_dirs:
        for path in sorted(input_dir.glob("*.jsonl")):
            task_to_files.setdefault(path.name, []).append(path)

    if not task_to_files:
        raise SystemExit("No jsonl files found in input directories.")

    for task_name, paths in sorted(task_to_files.items()):
        merged: dict[int, dict] = {}
        for path in paths:
            for record in load_records(path):
                index = int(record.get("index", len(merged) + 1))
                if args.prefer == "first":
                    merged.setdefault(index, record)
                else:
                    merged[index] = record

        output_path = output_dir / task_name
        with output_path.open("w", encoding="utf-8") as f:
            for _, record in sorted(merged.items()):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            json.dumps(
                {
                    "task": task_name,
                    "inputs": [str(p) for p in paths],
                    "merged_count": len(merged),
                },
                ensure_ascii=False,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
