#!/usr/bin/env python3
"""Deterministic scheduling-stage deadline-factor benchmark.

This study is deliberately separate from the aggregate MARL environment.  It
uses the committed decoded DAG metadata and compares four deterministic task
mapping rules on identical workflows and five disclosed machine rates.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FACTORS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
METHODS = ["SUP", "Fairness", "Min-Min", "Min-Max"]
MACHINE_RATES = np.asarray([1.00, 0.90, 0.80, 0.70, 0.60], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "data" / "processed" / "workflow_tasks.csv",
    )
    parser.add_argument("--workflows", type=int, default=500)
    parser.add_argument("--max-tasks", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "scheduling_deadline_sensitivity",
    )
    return parser.parse_args()


def parse_parents(value: object, valid: set[int]) -> Tuple[int, ...]:
    if pd.isna(value) or str(value).strip() == "":
        return ()
    result = []
    for token in str(value).split(";"):
        try:
            parent = int(float(token))
        except ValueError:
            continue
        if parent in valid and parent not in result:
            result.append(parent)
    return tuple(result)


def topological_order(nodes: Sequence[int], parents: Dict[int, Tuple[int, ...]]) -> List[int]:
    children = {node: [] for node in nodes}
    indegree = {node: len(parents[node]) for node in nodes}
    for node in nodes:
        for parent in parents[node]:
            children[parent].append(node)
    ready = deque(sorted(node for node in nodes if indegree[node] == 0))
    order: List[int] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) != len(nodes):
        raise ValueError("cycle after retained-edge reconstruction")
    return order


def load_workflows(path: Path, limit: int, max_tasks: int):
    table = pd.read_csv(path)
    required = {"raw_row", "job_name", "node_id", "predecessor_ids", "start_time", "end_time"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"missing scheduling columns: {sorted(missing)}")
    workflows = []
    for job_name, group in table.groupby("job_name", sort=False):
        group = group.sort_values("raw_row").drop_duplicates("node_id", keep="first")
        if not 2 <= len(group) <= max_tasks:
            continue
        nodes = [int(value) for value in group["node_id"]]
        valid = set(nodes)
        parents = {
            int(row.node_id): parse_parents(row.predecessor_ids, valid)
            for row in group.itertuples(index=False)
        }
        duration = {
            int(row.node_id): max(float(row.end_time) - float(row.start_time), 1.0)
            for row in group.itertuples(index=False)
        }
        try:
            order = topological_order(nodes, parents)
        except ValueError:
            continue
        reference_finish: Dict[int, float] = {}
        for node in order:
            release = max((reference_finish[parent] for parent in parents[node]), default=0.0)
            reference_finish[node] = release + duration[node]
        baseline = max(reference_finish.values())
        workflows.append((str(job_name), order, parents, duration, reference_finish, baseline))
        if len(workflows) == limit:
            break
    if len(workflows) < limit:
        raise ValueError(f"requested {limit} workflows but retained only {len(workflows)}")
    return workflows


def schedule(workflow, method: str, factor: float) -> float:
    _, order, parents, duration, reference_finish, _ = workflow
    unscheduled = set(order)
    finish: Dict[int, float] = {}
    machine_available = np.zeros(len(MACHINE_RATES), dtype=np.float64)
    machine_work = np.zeros(len(MACHINE_RATES), dtype=np.float64)
    rank = {node: index for index, node in enumerate(order)}

    while unscheduled:
        ready = [
            node for node in order
            if node in unscheduled and all(parent in finish for parent in parents[node])
        ]
        if not ready:
            raise RuntimeError("no ready task in an acyclic workflow")
        candidates = []
        for node in ready:
            predecessor_finish = max((finish[parent] for parent in parents[node]), default=0.0)
            efts = np.maximum(machine_available, predecessor_finish) + duration[node] / MACHINE_RATES
            best_machine = int(np.argmin(efts))
            best_eft = float(efts[best_machine])
            if method == "SUP":
                subdeadline = factor * reference_finish[node]
                key = (subdeadline - best_eft, subdeadline, rank[node])
            elif method == "Min-Min":
                key = (best_eft, rank[node])
            elif method == "Min-Max":
                key = (-best_eft, rank[node])
            elif method == "Fairness":
                key = (rank[node],)
                best_machine = min(
                    range(len(MACHINE_RATES)),
                    key=lambda index: (machine_work[index], efts[index], index),
                )
                best_eft = float(efts[best_machine])
            else:
                raise ValueError(method)
            candidates.append((key, node, best_machine, best_eft))
        _, node, machine, completion = min(candidates, key=lambda item: item[0])
        finish[node] = completion
        machine_available[machine] = completion
        machine_work[machine] += duration[node] / MACHINE_RATES[machine]
        unscheduled.remove(node)
    return max(finish.values())


def main() -> None:
    args = parse_args()
    workflows = load_workflows(args.tasks, args.workflows, args.max_tasks)
    misses = {method: [] for method in METHODS}
    makespan_ratio = {method: [] for method in METHODS}
    for factor in FACTORS:
        for method in METHODS:
            ratios = np.asarray(
                [schedule(workflow, method, factor) / workflow[-1] for workflow in workflows],
                dtype=np.float64,
            )
            makespan_ratio[method].append(float(np.mean(ratios)))
            misses[method].append(float(np.mean(ratios > factor + 1e-12)))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "deadline_sensitivity.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["deadline_factor", *METHODS])
        for index, factor in enumerate(FACTORS):
            writer.writerow([factor, *[misses[method][index] for method in METHODS]])
    try:
        input_label = str(args.tasks.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        input_label = args.tasks.name
    payload = {
        "input": input_label,
        "workflow_selection": f"first {args.workflows} valid file-order workflows with 2-{args.max_tasks} tasks",
        "workflows": args.workflows,
        "machine_rates": MACHINE_RATES.tolist(),
        "duration": "max(end_time-start_time, 1) trace time units",
        "deadline": "factor times homogeneous-rate critical-path completion",
        "methods": {
            "SUP": "minimum proportional-subdeadline slack; earliest-finish machine",
            "Fairness": "topological task order; least accumulated normalized-work machine",
            "Min-Min": "ready task having the minimum earliest finish",
            "Min-Max": "ready task having the maximum of its minimum finish times",
        },
        "miss_ratio": misses,
        "mean_makespan_over_reference": makespan_ratio,
    }
    (args.output / "metadata_and_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    fig, axis = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    styles = ["o-", "s-", "^-", "D-"]
    for method, style in zip(METHODS, styles):
        axis.plot(FACTORS, misses[method], style, linewidth=1.8, markersize=4.5, label=method)
    axis.set_xlabel("Synthetic deadline factor F")
    axis.set_ylabel("Workflow deadline-miss ratio")
    axis.set_ylim(bottom=0.0)
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    fig.savefig(args.output / "deadline_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(args.output / "deadline_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(misses, indent=2))


if __name__ == "__main__":
    main()