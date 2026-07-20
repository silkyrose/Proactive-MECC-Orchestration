#!/usr/bin/env python3
"""Run the aligned experiment protocol without changing figure groupings."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "aligned_equal_budget_v4"
FORMAL_SEEDS = (11, 23, 37, 41, 53, 67, 79, 83, 97, 109)
sys.path.insert(0, str(ROOT / "experiments"))
from aligned_protocol import build_protocol_inputs, load_protocol_inputs


@dataclass(frozen=True)
class Arm:
    key: str
    algo: str
    mode: str
    fallback: bool = True
    scheduler: str = "SUP"


STRUCTURAL_ARMS = tuple(
    Arm(
        "random_%s_%s" % (mode, "fallback" if fallback else "no_fallback"),
        "RANDOMOFFLOAD",
        mode,
        fallback=fallback,
    )
    for mode in ("pure", "forecast", "full")
    for fallback in (True, False)
)

LEARNER_SMOKE_ARMS = (
    Arm("maddpg_full", "MADDPG", "full"),
    Arm("mappo_full", "MAPPO", "full"),
)

# These unique runs supply the original Groups 1, 3, and 4, plus the full
# 3 x 2 provisioning/fallback mechanism matrix. The old aggregate
# scheduler=Random label is intentionally excluded: task scheduling is tested
# in the separate reconstructed-DAG benchmark.
FORMAL_ARMS = (
    Arm("maddpg_pure", "MADDPG", "pure"),
    Arm("maddpg_pure_no_fallback", "MADDPG", "pure", fallback=False),
    Arm("maddpg_forecast", "MADDPG", "forecast"),
    Arm("maddpg_forecast_no_fallback", "MADDPG", "forecast", fallback=False),
    Arm("maddpg_full", "MADDPG", "full"),
    Arm("maddpg_full_no_fallback", "MADDPG", "full", fallback=False),
    Arm("pred_maddpg_pure", "PRED_MADDPG", "pure"),
    Arm("mappo_pure", "MAPPO", "pure"),
    Arm("mappo_full", "MAPPO", "full"),
    Arm("randomoffload_full", "RANDOMOFFLOAD", "full"),
    Arm("saddpg_full", "SADDPG", "full"),
    Arm("madqn_full", "MADQN", "full"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=("structural", "learner-smoke", "formal"),
        required=True,
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=11,
                        help="seed used by either smoke phase")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="*", default=None,
                        help="optional arm keys")
    return parser.parse_args()


def phase_settings(phase: str, seed: int):
    if phase == "structural":
        return STRUCTURAL_ARMS, (seed,), 1, 1, 12, 0
    if phase == "learner-smoke":
        return LEARNER_SMOKE_ARMS, (seed,), 100, 100, 12, 0
    return FORMAL_ARMS, FORMAL_SEEDS, 8000, 100, 144, 10000


def run_name(arm: Arm, seed: int) -> str:
    suffix = "_no_fallback" if not arm.fallback else ""
    return "%s_%s%s_seed_%d" % (
        arm.algo.lower(), arm.mode, suffix, seed
    )


def is_complete(run_dir: Path, arm: Arm, seed: int,
                episodes: int, evaluation_periods: int,
                git_commit_sha: str) -> bool:
    marker_path = run_dir / "COMPLETED.json"
    manifest_path = run_dir / "manifest.json"
    if not marker_path.is_file() or not manifest_path.is_file():
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return all((
        marker.get("status") == "complete",
        marker.get("protocol_version") == PROTOCOL_VERSION,
        manifest.get("protocol_version") == PROTOCOL_VERSION,
        manifest.get("algo") == arm.algo,
        manifest.get("mode") == arm.mode,
        manifest.get("scheduler") == arm.scheduler,
        bool(manifest.get("disable_reactive_fallback")) == (not arm.fallback),
        manifest.get("seed") == seed,
        manifest.get("num_episodes") == episodes,
        manifest.get("evaluation_periods") == evaluation_periods,
        manifest.get("reward_scale") == 10.0,
        manifest.get("batch_size") == 1024,
        manifest.get("git_commit_sha") == git_commit_sha,
        manifest.get("git_worktree_dirty") is False,
    ))


def build_command(arm: Arm, seed: int, phase: str, experiment_name: str,
                  episodes: int, save_rate: int, evaluation_periods: int,
                  warmup_steps: int) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "experiments" / "train.py"),
        "--algo", arm.algo,
        "--mode", arm.mode,
        "--scheduler", arm.scheduler,
        "--num-episodes", str(episodes),
        "--save-rate", str(save_rate),
        "--evaluation-periods", str(evaluation_periods),
        "--max-episode-len", "25",
        "--batch-size", "1024",
        "--num-units", "64",
        "--gamma", "0.95",
        "--lr", "0.0001",
        "--warmup-steps", str(warmup_steps),
        "--reward-scale", "10",
        "--ppo-batch-size", "2000",
        "--ppo-clip", "0.2",
        "--ppo-epochs", "4",
        "--ppo-entropy-coef", "0.01",
        "--gae-lambda", "0.95",
        "--edge-capacity-ceiling", "1500",
        "--cloud-capacity", "6000",
        "--macro-window", "6",
        "--forecast-lag", "24",
        "--mc-samples", "2000",
        "--seed", str(seed),
        "--plots-dir", str(ROOT / "results" / "protocol_v4" / phase),
        "--exp-name", experiment_name,
    ]
    if not arm.fallback:
        command.append("--disable-reactive-fallback")
    return command


def execute(command: list[str]) -> None:
    environment = os.environ.copy()
    if os.name == "nt":
        dll_directory = Path(sys.prefix) / "Library" / "bin"
        if dll_directory.is_dir():
            environment["PATH"] = (
                str(dll_directory) + os.pathsep + environment.get("PATH", "")
            )
    environment.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    dependencies = [
        str(ROOT / "third_party" / "maddpg"),
        str(ROOT / "third_party" / "multiagent-particle-envs"),
    ]
    existing = environment.get("PYTHONPATH")
    if existing:
        dependencies.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(dependencies)
    environment["PYTHONUTF8"] = "1"
    environment["TF_CPP_MIN_LOG_LEVEL"] = "2"
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def ensure_protocol_cache(experiment_root: Path) -> None:
    """Create the shared float64 cache once before any concurrent child run."""
    experiment_root.mkdir(parents=True, exist_ok=True)
    cache_path = experiment_root / "provisioning_inputs.npz"
    rebuild = not cache_path.is_file()
    if not rebuild:
        cached = np.load(cache_path, allow_pickle=False)
        rebuild = cached["actual_demand"].dtype != np.dtype(np.float64)
    if rebuild:
        protocol = build_protocol_inputs(
            ROOT / "data" / "processed" / "lambda.csv",
            periods=288,
            lag=24,
            macro_window=6,
            mc_samples=2000,
            edge_capacity_ceiling=1500.0,
        )
        protocol.save(cache_path)
    load_protocol_inputs(cache_path)


def main() -> None:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("jobs must be positive")
    arms, seeds, episodes, save_rate, evaluation_periods, warmup = (
        phase_settings(args.phase, args.seed)
    )
    git_commit_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    worktree_status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip()
    if args.phase == "formal" and worktree_status:
        raise RuntimeError(
            "formal runs require a clean committed worktree; commit the frozen code first"
        )
    if args.only:
        requested = set(args.only)
        arms = tuple(arm for arm in arms if arm.key in requested)
        missing = requested.difference(arm.key for arm in arms)
        if missing:
            raise ValueError("unknown arm keys: %s" % sorted(missing))

    experiment_name = "%s_%s" % (PROTOCOL_VERSION, args.phase.replace("-", "_"))
    experiment_root = (
        ROOT / "results" / "protocol_v4" / args.phase / experiment_name
    )
    ensure_protocol_cache(experiment_root)
    run_plan = {
        "protocol_version": PROTOCOL_VERSION,
        "phase": args.phase,
        "git_commit_sha": git_commit_sha,
        "git_worktree_dirty_at_launch": bool(worktree_status),
        "seeds": list(seeds),
        "episodes": episodes,
        "save_rate": save_rate,
        "evaluation_periods": evaluation_periods,
        "warmup_steps": warmup,
        "reward_divisor": 10.0,
        "arms": [asdict(arm) for arm in arms],
    }
    (experiment_root / "frozen_run_plan.json").write_text(
        json.dumps(run_plan, indent=2), encoding="utf-8"
    )
    tasks = []
    for arm in arms:
        for seed in seeds:
            run_dir = experiment_root / run_name(arm, seed)
            if not args.force and is_complete(
                run_dir, arm, seed, episodes, evaluation_periods,
                git_commit_sha,
            ):
                print("SKIP complete:", arm.key, seed, flush=True)
                continue
            command = build_command(
                arm, seed, args.phase, experiment_name,
                episodes, save_rate, evaluation_periods, warmup,
            )
            tasks.append((arm.key, seed, command))

    for key, seed, command in tasks:
        print("QUEUE:", key, seed, " ".join(command), flush=True)
    if args.dry_run or not tasks:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        future_map = {
            executor.submit(execute, command): (key, seed)
            for key, seed, command in tasks
        }
        for future in as_completed(future_map):
            key, seed = future_map[future]
            try:
                future.result()
                print("DONE:", key, seed, flush=True)
            except Exception as error:
                failures.append((key, seed, repr(error)))
                print("FAILED:", key, seed, repr(error), flush=True)
    if failures:
        raise RuntimeError("failed protocol runs: %r" % failures)


if __name__ == "__main__":
    main()
