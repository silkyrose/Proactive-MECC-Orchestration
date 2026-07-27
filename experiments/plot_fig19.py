#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate manuscript Fig. 19 from resource metrics saved by train.py.

The script reads the three single-seed MADDPG configurations:
  1. pure fixed-capacity baseline
  2. deterministic forecast-capacity variant
  3. Forecast + MC full variant

Expected files in each run directory:
  memory.pkl  - process RSS in MB, averaged every save interval
  comm.pkl    - modeled observation/broadcast payload proxy in KB
  time.pkl    - wall-clock seconds per episode, averaged every save interval

For a paper-consistent Fig. 19, produce these inputs in the same CPU-only
environment. GPU and CPU wall-clock curves must not be mixed.
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASES = [
    (
        "ablation_maddpg_pure_sup",
        "maddpg_pure_sup_seed_{seed}",
        "Baseline (Pure MADDPG)",
    ),
    (
        "ablation_maddpg_forecast_sup",
        "maddpg_forecast_sup_seed_{seed}",
        "MADDPG + Forecast",
    ),
    (
        "sota_proposed_maddpg_full_sup",
        "maddpg_full_sup_seed_{seed}",
        "Proposed (Forecast + MC)",
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot Fig. 19 system-cost diagnostic."
    )
    parser.add_argument(
        "--plots-dir",
        default="./learning_curves/",
        help="Root directory containing the run_all.py outputs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Single representative seed used for the diagnostic.",
    )
    parser.add_argument(
        "--save-rate",
        type=int,
        default=100,
        help="Episodes represented by one saved point.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=5000,
        help="Maximum x-axis episode displayed; use 0 for all points.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Rolling-mean window in saved points.",
    )
    parser.add_argument(
        "--output",
        default="Fig19_System_Cost_Diagnostic",
        help="Output basename without extension.",
    )
    return parser.parse_args()


def locate_run(root, case_id, run_pattern, seed):
    expected = root / case_id / run_pattern.format(seed=seed)
    if expected.is_dir():
        return expected

    # Compatibility with older/newer run-name suffixes.
    matches = sorted(
        (root / case_id).glob("*_seed_%d" % seed)
        if (root / case_id).is_dir()
        else []
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            "No seed-%d run directory found under %s"
            % (seed, root / case_id)
        )
    raise RuntimeError(
        "Multiple seed-%d run directories found under %s: %s"
        % (seed, root / case_id, matches)
    )


def load_metric(run_dir, metric):
    path = run_dir / ("%s.pkl" % metric)
    if not path.is_file():
        raise FileNotFoundError(
            "Missing %s. Finish the corresponding training run first." % path
        )
    with path.open("rb") as stream:
        values = np.asarray(pickle.load(stream), dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Invalid metric data in %s" % path)
    return values


def smooth(values, window):
    return (
        pd.Series(values)
        .rolling(window=max(int(window), 1), min_periods=1)
        .mean()
        .to_numpy()
    )


def main():
    args = parse_args()
    root = Path(args.plots_dir).expanduser().resolve()

    data = {}
    for case_id, run_pattern, label in CASES:
        run_dir = locate_run(root, case_id, run_pattern, args.seed)
        data[label] = {
            "run_dir": run_dir,
            "memory": load_metric(run_dir, "memory"),
            "comm": load_metric(run_dir, "comm"),
            "time": load_metric(run_dir, "time"),
        }
        print("%s -> %s" % (label, run_dir))

    metrics = [
        ("memory", "Memory Consumption", "Usage (MB)"),
        ("comm", "Communication Overhead", "Data (KB)"),
        ("time", "Training Efficiency", "Time (s/ep)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    for axis, (metric, title, ylabel) in zip(axes, metrics):
        for label, record in data.items():
            values = record[metric]
            episodes = (
                np.arange(1, len(values) + 1, dtype=np.int64)
                * args.save_rate
            )
            if args.max_episodes > 0:
                keep = episodes <= args.max_episodes
                episodes = episodes[keep]
                values = values[keep]

            axis.plot(
                episodes,
                smooth(values, args.smooth_window),
                label=label,
            )

        axis.set_title(title)
        axis.set_xlabel("Episodes")
        axis.set_ylabel(ylabel)
        axis.grid(True, linestyle=":", alpha=0.65)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    output_base = root / args.output
    fig.savefig(str(output_base) + ".pdf", bbox_inches="tight")
    fig.savefig(str(output_base) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved: %s.pdf" % output_base)
    print("Saved: %s.png" % output_base)


if __name__ == "__main__":
    main()
