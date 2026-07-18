#!/usr/bin/env python3
"""Run one configuration for the ten fixed seeds in data/processed/seeds.txt."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="MADDPG")
    parser.add_argument("--mode", default="full")
    parser.add_argument("--scheduler", default="SUP")
    parser.add_argument("--num-episodes", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(line) for line in (ROOT / "data" / "processed" / "seeds.txt").read_text().splitlines() if line]
    for seed in seeds:
        command = [
            sys.executable,
            str(ROOT / "experiments" / "train.py"),
            "--algo",
            args.algo,
            "--mode",
            args.mode,
            "--scheduler",
            args.scheduler,
            "--num-episodes",
            str(args.num_episodes),
            "--seed",
            str(seed),
            "--exp-name",
            f"{args.algo}_{args.scheduler}_seed{seed}",
        ]
        print("Running:", " ".join(command))
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
