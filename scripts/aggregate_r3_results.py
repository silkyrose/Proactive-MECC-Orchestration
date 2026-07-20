#!/usr/bin/env python3
"""Aggregate reviewer-held-out results without touching manuscript figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
METRICS = ["latency", "d1", "deadline_miss_ratio", "tardiness", "reward"]

# The first group is exactly the manuscript's original four-method framework.
# The second group is a separate reviewer-only mechanism intervention.
GROUPS = {
    "original_four_methods": [
        {
            "key": "MAPPO + SUP (pure)",
            "short": "MAPPO+SUP\n(pure)",
            "pattern": "mappo_pure_seed_{seed}",
            "algo": "MAPPO",
            "mode": "pure",
            "disable_fallback": False,
        },
        {
            "key": "Pred_MADDPG + SUP (pure)",
            "short": "Pred-MADDPG+SUP\n(pure)",
            "pattern": "pred_maddpg_pure_seed_{seed}",
            "algo": "PRED_MADDPG",
            "mode": "pure",
            "disable_fallback": False,
        },
        {
            "key": "Proposed: MADDPG + SUP (full)",
            "short": "MADDPG+SUP\n(full)",
            "pattern": "maddpg_full_seed_{seed}",
            "algo": "MADDPG",
            "mode": "full",
            "disable_fallback": False,
        },
        {
            "key": "Full MAPPO + SUP (solver substitution)",
            "short": "MAPPO+SUP\n(full)",
            "pattern": "mappo_full_seed_{seed}",
            "algo": "MAPPO",
            "mode": "full",
            "disable_fallback": False,
        },
    ],
    "supplemental_mechanisms": [
        {
            "key": "Fixed capacity (pure MADDPG + SUP)",
            "short": "Fixed capacity\n(pure)",
            "pattern": "maddpg_pure_seed_{seed}",
            "algo": "MADDPG",
            "mode": "pure",
            "disable_fallback": False,
        },
        {
            "key": "Forecast feature with fixed capacity (Pred_MADDPG + SUP)",
            "short": "Forecast feature\n(pure)",
            "pattern": "pred_maddpg_pure_seed_{seed}",
            "algo": "PRED_MADDPG",
            "mode": "pure",
            "disable_fallback": False,
        },
        {
            "key": "Deterministic forecast capacity (MADDPG + SUP)",
            "short": "Forecast capacity\n(forecast)",
            "pattern": "maddpg_forecast_seed_{seed}",
            "algo": "MADDPG",
            "mode": "forecast",
            "disable_fallback": False,
        },
        {
            "key": "Forecast+MC (MADDPG + SUP)",
            "short": "Forecast+MC\n(full)",
            "pattern": "maddpg_full_seed_{seed}",
            "algo": "MADDPG",
            "mode": "full",
            "disable_fallback": False,
        },
        {
            "key": "Full + SUP (fallback off; additional control)",
            "short": "Full + SUP\n(fallback off)",
            "pattern": "maddpg_full_no_fallback_seed_{seed}",
            "algo": "MADDPG",
            "mode": "full",
            "disable_fallback": True,
        },
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main-root",
        type=Path,
        default=Path("results/reviewer_r3_equal_budget_10seed"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/aggregate"),
    )
    return parser.parse_args()


def verify_manifest(run_dir: Path, arm: dict, seed: int) -> None:
    manifest_path = run_dir / "manifest.json"
    marker_path = run_dir / "COMPLETED.json"
    if not manifest_path.is_file() or not marker_path.is_file():
        raise FileNotFoundError(f"incomplete retained run: {run_dir}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "algo": arm["algo"],
        "mode": arm["mode"],
        "seed": seed,
        "scheduler": "SUP",
        "num_episodes": 8000,
        "max_episode_len": 25,
        "batch_size": 1024,
        "num_units": 64,
    }
    if marker.get("status") != "complete":
        raise RuntimeError(f"non-complete marker: {marker_path}")
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise RuntimeError(
                f"manifest mismatch for {run_dir}: {field}={manifest.get(field)!r}, "
                f"expected {value!r}"
            )
    disabled = bool(manifest.get("disable_reactive_fallback", False))
    if disabled != arm["disable_fallback"]:
        raise RuntimeError(
            f"fallback intervention mismatch for {run_dir}: {disabled}"
        )
    if arm["algo"] == "PRED_MADDPG":
        expected_profile = "forecast_feature_with_fixed_capacity_no_mc"
        if manifest.get("information_profile") != expected_profile:
            raise RuntimeError(
                f"prediction baseline profile mismatch for {run_dir}"
            )


def load_seed_means(root: Path, arm: dict) -> dict[str, list[float]]:
    values = {metric: [] for metric in METRICS}
    for seed in SEEDS:
        run_dir = root / arm["pattern"].format(seed=seed)
        verify_manifest(run_dir, arm, seed)
        summary_path = run_dir / "evaluation_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for metric in METRICS:
            values[metric].append(float(summary[metric]["mean"]))
    return values


def summarize(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    n = len(array)
    sample_sd = float(np.std(array, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sample_sd / math.sqrt(n))
    mean = float(np.mean(array))
    return {
        "n_seeds": n,
        "mean": mean,
        "sample_sd": sample_sd,
        "ci95_half_width": half,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def display_value(metric: str, value: float) -> float:
    if metric == "latency":
        return value * 1000.0
    if metric == "d1":
        return value * 1e6
    if metric == "deadline_miss_ratio":
        return value * 100.0
    if metric == "tardiness":
        return value * 1000.0
    return value


def display_unit(metric: str) -> str:
    return {
        "latency": "ms",
        "d1": "x10^-6 displayed scale",
        "deadline_miss_ratio": "%",
        "tardiness": "x10^-3 reward penalty",
        "reward": "scaled return",
    }[metric]


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "statistical_unit": "one frozen-policy held-out mean per seed",
        "held_out_periods_per_seed": 144,
        "seeds": SEEDS,
        "t_critical_df9": float(stats.t.ppf(0.975, 9)),
        "groups": {},
    }
    rows = []
    for group_name, arms in GROUPS.items():
        group_payload = {"order": [], "short_labels": {}, "arms": {}, "seed_means": {}}
        for arm in arms:
            key = arm["key"]
            raw = load_seed_means(args.main_root, arm)
            aggregate = {metric: summarize(raw[metric]) for metric in METRICS}
            group_payload["order"].append(key)
            group_payload["short_labels"][key] = arm["short"]
            group_payload["arms"][key] = aggregate
            group_payload["seed_means"][key] = raw
            for metric in METRICS:
                item = aggregate[metric]
                rows.append([
                    group_name,
                    key,
                    metric,
                    display_unit(metric),
                    item["n_seeds"],
                    display_value(metric, item["mean"]),
                    display_value(metric, item["sample_sd"]),
                    display_value(metric, item["ci95_half_width"]),
                    display_value(metric, item["ci95_low"]),
                    display_value(metric, item["ci95_high"]),
                ])
        payload["groups"][group_name] = group_payload

    (args.output / "aggregate_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (args.output / "aggregate_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "group", "arm", "metric", "unit", "n_seeds", "mean",
            "sample_sd", "ci95_half_width", "ci95_low", "ci95_high",
        ])
        writer.writerows(rows)
    print(f"Wrote held-out aggregates only to {args.output}")
    print("Manuscript Group1-Group4 figure files were not touched.")


if __name__ == "__main__":
    main()