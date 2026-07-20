#!/usr/bin/env python3
"""Regenerate the separate DAG scheduling inputs from Alibaba batch_task.csv.

The authoritative 10,000-row aggregate MARL input is committed separately and
is deliberately not overwritten by this scheduling-layer preprocessor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import OrderedDict
from pathlib import Path


FIELDS = [
    "task_name",
    "instance_num",
    "job_name",
    "task_type",
    "status",
    "start_time",
    "end_time",
    "plan_cpu",
    "plan_mem",
]
INVALID_RESOURCE_SENTINELS = {-1.0, 101.0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def decode_task_name(task_name: str) -> tuple[str, list[str]]:
    """Decode Alibaba's numeric DAG convention, e.g. M5_3_4 -> 5 <- {3, 4}."""
    numeric_tokens = re.findall(r"\d+", task_name)
    if not numeric_tokens:
        raise ValueError(f"No numeric DAG tokens in task_name={task_name!r}")
    return numeric_tokens[0], numeric_tokens[1:]


def is_non_dag_name(task_name: str) -> bool:
    return task_name.startswith("task") or task_name.startswith("MergeTask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="Path to Alibaba 2018 batch_task.csv")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--bins", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rows <= 0 or args.bins <= 0:
        raise ValueError("--rows and --bins must be positive")
    if not args.raw.is_file():
        raise FileNotFoundError(args.raw)

    args.output.mkdir(parents=True, exist_ok=True)
    retained: list[dict[str, object]] = []
    selected_rows = 0

    with args.raw.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for raw_index, values in enumerate(reader):
            if raw_index >= args.rows:
                break
            selected_rows += 1
            if len(values) != len(FIELDS):
                continue
            row = dict(zip(FIELDS, values))
            required = ("task_name", "job_name", "start_time", "instance_num")
            if any(not row[name].strip() for name in required):
                continue
            instance_num = as_float(row["instance_num"])
            start_time = as_float(row["start_time"])
            if instance_num is None or instance_num <= 0 or start_time is None:
                continue
            if is_non_dag_name(row["task_name"]):
                continue
            try:
                node_id, predecessors = decode_task_name(row["task_name"])
            except ValueError:
                continue

            plan_cpu = as_float(row["plan_cpu"])
            plan_mem = as_float(row["plan_mem"])
            cpu_cores = None if plan_cpu in INVALID_RESOURCE_SENTINELS or plan_cpu is None else plan_cpu / 100.0
            mem_norm = None if plan_mem in INVALID_RESOURCE_SENTINELS else plan_mem
            retained.append(
                {
                    "raw_row": raw_index + 1,
                    "job_name": row["job_name"],
                    "task_name": row["task_name"],
                    "node_id": node_id,
                    "predecessor_ids": ";".join(predecessors),
                    "instance_num": int(instance_num),
                    "task_type": row["task_type"],
                    "status": row["status"],
                    "start_time": int(start_time),
                    "end_time": row["end_time"],
                    "plan_cpu_cores": "" if cpu_cores is None else cpu_cores,
                    "plan_mem_normalized": "" if mem_norm is None else mem_norm,
                }
            )

    if not retained:
        raise RuntimeError("No DAG rows remained after filtering")

    task_path = args.output / "workflow_tasks.csv"
    with task_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(retained[0]))
        writer.writeheader()
        writer.writerows(retained)

    workflows: OrderedDict[str, dict[str, object]] = OrderedDict()
    for task_index, row in enumerate(retained):
        name = str(row["job_name"])
        if name not in workflows:
            workflows[name] = {
                "job_name": name,
                "start_index": task_index,
                "end_index": task_index,
                "task_count": 0,
                "total_instances": 0,
                "release_time": int(row["start_time"]),
            }
        workflow = workflows[name]
        workflow["end_index"] = task_index
        workflow["task_count"] = int(workflow["task_count"]) + 1
        workflow["total_instances"] = int(workflow["total_instances"]) + int(row["instance_num"])
        workflow["release_time"] = min(int(workflow["release_time"]), int(row["start_time"]))

    summary_path = args.output / "workflow_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["job_name", "start_index", "end_index", "task_count", "total_instances", "release_time"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(workflows.values())

    # Scheduling-only aggregate summary; this does not overwrite the committed MARL input.
    with (args.output / "scheduling_MAjobinput.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for workflow in workflows.values():
            writer.writerow(
                [
                    workflow["job_name"],
                    workflow["start_index"],
                    workflow["end_index"],
                    workflow["total_instances"],
                ]
            )

    starts = [int(row["start_time"]) for row in retained]
    t_min, t_max = min(starts), max(starts)
    width = max((t_max - t_min) / args.bins, 1.0)
    arrivals = [0] * args.bins
    for row in retained:
        index = int((int(row["start_time"]) - t_min) / width)
        index = min(max(index, 0), args.bins - 1)
        arrivals[index] += int(row["instance_num"])

    with (args.output / "arrival_100bins.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "y"])
        for index, count in enumerate(arrivals):
            writer.writerow([int(t_min + index * width), count])

    seeds = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
    (args.output / "seeds.txt").write_text("\n".join(map(str, seeds)) + "\n", encoding="utf-8")
    metadata = {
        "raw_file": args.raw.name,
        "raw_size_bytes": args.raw.stat().st_size,
        "raw_sha256": sha256(args.raw),
        "layer": "separate DAG scheduling study",
        "selected_raw_rows": selected_rows,
        "retained_dag_rows": len(retained),
        "workflow_count": len(workflows),
        "arrival_bins": args.bins,
        "arrival_interval": [t_min, t_max],
        "seeds": seeds,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
