#!/usr/bin/env python3
"""Verify retained inputs, metadata, paths, and obsolete-claim removal."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml",
    ".cfg", ".ini", ".cff", ".ps1", ".sh"
}
EXPECTED = {
    "data/MAjobinput.csv": (
        13_011,
        "9397934A7FB40344814B1C19937C7A1096E9532D2AF54941B8CCBB6B9F977EFC",
    ),
    "data/processed/MAjobinput.csv": (
        10_000,
        "B44CF865AF452C3C0F31F2DF94CEE5D2039B644AD4CA70880B9906E18F6D6667",
    ),
    "data/processed/lambda.csv": (
        1_980,
        "614FACD3E2066DB59F84996A86FE8B7FD783B9BB60D16A30D76FE19767691A66",
    ),
}
FORBIDDEN = [
    re.compile(r"[A-Z]:[/\\](?:!paper|Users|ali)", re.IGNORECASE),
    re.compile(r"(?i)(password|passwd|api[_-]?key|secret|token)\s*[:=]\s*['\"][^'\"]+"),
    re.compile(r"(?i)SOTA\s*[12]"),
    re.compile(r"from\s+prophet\s+import|Prophet\s*\("),
    re.compile(r"1\.0\s*/\s*\(\s*mu\s*-\s*lam\s*\)"),
    re.compile(r"MAjobinput_used\.csv"),
]
LEGACY_PROPHET_SCRIPT = 'experiments/SADDPG_train.py'

RERUN_SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
RERUN_ARMS = {
    "mappo_pure": ("MAPPO", "pure", False),
    "pred_maddpg_pure": ("PRED_MADDPG", "pure", False),
    "maddpg_full": ("MADDPG", "full", False),
    "mappo_full": ("MAPPO", "full", False),
    "maddpg_pure": ("MADDPG", "pure", False),
    "maddpg_forecast": ("MADDPG", "forecast", False),
    "maddpg_full_no_fallback": ("MADDPG", "full", True),
}
RERUN_METRICS = [
    "latency", "d1", "deadline_miss_ratio", "tardiness", "reward",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def main() -> int:
    failures: list[str] = []
    for relative, (expected_rows, expected_hash) in EXPECTED.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing required input: {relative}")
            continue
        actual_rows = line_count(path)
        actual_hash = sha256(path)
        if actual_rows != expected_rows:
            failures.append(
                f"row mismatch for {relative}: {actual_rows} != {expected_rows}"
            )
        if actual_hash != expected_hash:
            failures.append(
                f"checksum mismatch for {relative}: {actual_hash} != {expected_hash}"
            )

    seeds_path = ROOT / "data" / "processed" / "seeds.txt"
    expected_seeds = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
    if seeds_path.is_file():
        seeds = [int(value) for value in seeds_path.read_text().split()]
        if seeds != expected_seeds:
            failures.append(f"seed mismatch: {seeds!r}")
    else:
        failures.append("missing data/processed/seeds.txt")

    config_path = ROOT / "config" / "default.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["training"]["seeds"] != expected_seeds:
            failures.append("config seed list does not match seeds.txt")
        if config["action"]["actor_logits"] != 30:
            failures.append("actor logit dimension must be 30")
        if config["action"]["observation_dimension"] != 18:
            failures.append("observation dimension must be 18")
    except (OSError, KeyError, ValueError) as error:
        failures.append(f"invalid config/default.json: {error}")

    rerun_root = ROOT / "results" / "reviewer_r3_equal_budget_10seed"
    expected_runs = {
        f"{prefix}_seed_{seed}"
        for prefix in RERUN_ARMS
        for seed in RERUN_SEEDS
    }
    if not rerun_root.is_dir():
        failures.append("missing ten-seed reviewer rerun directory")
    else:
        actual_runs = {path.name for path in rerun_root.iterdir() if path.is_dir()}
        for name in sorted(expected_runs - actual_runs):
            failures.append(f"missing reviewer rerun: {name}")
        for name in sorted(actual_runs - expected_runs):
            failures.append(f"unexpected reviewer rerun directory: {name}")

        common = {
            "num_episodes": 8000,
            "max_episode_len": 25,
            "batch_size": 1024,
            "num_units": 64,
            "training_steps": 200000,
            "held_out_evaluation_periods": 144,
            "reward_scale": 10.0,
            "edge_capacity_ceiling": 1500.0,
            "cloud_capacity": 6000.0,
            "scheduler": "SUP",
        }
        for prefix, (algo, mode, fallback_disabled) in RERUN_ARMS.items():
            for seed in RERUN_SEEDS:
                run_name = f"{prefix}_seed_{seed}"
                run_dir = rerun_root / run_name
                if not run_dir.is_dir():
                    continue
                required = [
                    "manifest.json", "evaluation_summary.json",
                    "evaluation_raw.npz", "COMPLETED.json", "run.log",
                ]
                for filename in required:
                    path = run_dir / filename
                    if not path.is_file() or path.stat().st_size == 0:
                        failures.append(f"missing or empty {run_name}/{filename}")
                try:
                    manifest = json.loads(
                        (run_dir / "manifest.json").read_text(encoding="utf-8")
                    )
                    if manifest.get("algo") != algo or manifest.get("mode") != mode:
                        failures.append(f"algorithm/mode mismatch in {run_name}")
                    if manifest.get("seed") != seed:
                        failures.append(f"seed mismatch in {run_name}")
                    if bool(manifest.get("disable_reactive_fallback", False)) != fallback_disabled:
                        failures.append(f"fallback flag mismatch in {run_name}")
                    for key, expected in common.items():
                        if manifest.get(key) != expected:
                            failures.append(
                                f"manifest mismatch in {run_name}: {key}={manifest.get(key)!r}"
                            )
                    summary = json.loads(
                        (run_dir / "evaluation_summary.json").read_text(encoding="utf-8")
                    )
                    for metric in RERUN_METRICS:
                        if metric not in summary:
                            failures.append(f"missing {metric} summary in {run_name}")
                        elif summary[metric].get("n_periods") != 144:
                            failures.append(f"held-out period mismatch for {metric} in {run_name}")
                    completed = json.loads(
                        (run_dir / "COMPLETED.json").read_text(encoding="utf-8")
                    )
                    if completed.get("status") != "complete":
                        failures.append(f"incomplete marker in {run_name}")
                except (OSError, KeyError, ValueError) as error:
                    failures.append(f"invalid reviewer rerun {run_name}: {error}")

        index_path = rerun_root / "run_index.csv"
        try:
            with index_path.open(newline="", encoding="utf-8-sig") as handle:
                index_rows = list(csv.DictReader(handle))
            if len(index_rows) != 70:
                failures.append(f"run_index.csv has {len(index_rows)} rows, expected 70")
        except OSError as error:
            failures.append(f"invalid run_index.csv: {error}")

    aggregate_root = ROOT / "results" / "aggregate"
    for filename in [
        "aggregate_results.json", "aggregate_results.csv",
        "reply_original_four_10seed.pdf", "reply_mechanism_10seed.pdf",
    ]:
        path = aggregate_root / filename
        if not path.is_file() or path.stat().st_size == 0:
            failures.append(f"missing aggregate reviewer artifact: {filename}")

    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.resolve() == Path(__file__).resolve():
            continue
        size = path.stat().st_size
        if size > 50 * 1024 * 1024:
            failures.append(
                f"file exceeds 50 MiB: {path.relative_to(ROOT)} ({size} bytes)"
            )
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        relative = path.relative_to(ROOT).as_posix()
        for pattern in FORBIDDEN:
            if (
                relative == LEGACY_PROPHET_SCRIPT
                and pattern.pattern == FORBIDDEN[3].pattern
            ):
                continue
            if pattern.search(text):
                failures.append(
                    f"forbidden pattern {pattern.pattern!r}: {path.relative_to(ROOT)}"
                )

    if failures:
        print("Release verification failed:")
        print("\n".join(f"- {failure}" for failure in failures))
        return 1
    print("Release verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())