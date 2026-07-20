#!/usr/bin/env python3
"""Run one retained configuration for all ten disclosed seeds."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["MADDPG", "MAPPO", "PRED_MADDPG", "RANDOMOFFLOAD"], default="MADDPG")
    parser.add_argument(
        "--mode",
        choices=["pure", "forecast", "full"],
        default="full",
    )
    parser.add_argument("--num-episodes", type=int, default=8000)
    parser.add_argument("--exp-name", default="reviewer_r3_equal_budget")
    parser.add_argument(
        "--scheduler", choices=["SUP", "Random"], default="SUP",
        help=("retained aggregate-run interface label; formal runs use SUP. "
              "Run scheduling/benchmark_deadlines.py for task-level comparisons."))
    parser.add_argument("--disable-reactive-fallback", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [
        int(line)
        for line in (ROOT / "data" / "processed" / "seeds.txt").read_text().splitlines()
        if line
    ]
    episodes = 1 if args.algo in {"RANDOMOFFLOAD"} else args.num_episodes
    for seed in seeds:
        command = [
            sys.executable,
            str(ROOT / "experiments" / "train.py"),
            "--algo", args.algo,
            "--mode", args.mode,
            "--scheduler", args.scheduler,
            "--num-episodes", str(episodes),
            "--max-episode-len", "25",
            "--batch-size", "1024",
            "--num-units", "64",
            "--gamma", "0.95",
            "--lr", "0.0001",
            "--warmup-steps", "10000",
            "--reward-scale", "10",
            "--ppo-batch-size", "2000",
            "--ppo-clip", "0.2",
            "--ppo-epochs", "4",
            "--ppo-entropy-coef", "0.01",
            "--gae-lambda", "0.95",
            "--edge-capacity-ceiling", "1500",
            "--cloud-capacity", "6000",
            "--seed", str(seed),
            "--plots-dir", str(ROOT / "results" / "reruns"),
            "--exp-name", args.exp_name,
        ]
        if args.disable_reactive_fallback:
            command.append("--disable-reactive-fallback")
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()