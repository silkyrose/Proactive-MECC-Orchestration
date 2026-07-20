#!/usr/bin/env python3
"""Fail-fast checks for aligned protocol smoke and formal results."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VERSION = "aligned_equal_budget_v4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=("structural", "learner-smoke"), required=True
    )
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def load_run(phase: str, run_name: str):
    experiment = "%s_%s" % (VERSION, phase.replace("-", "_"))
    run_dir = ROOT / "results" / "protocol_v4" / phase / experiment / run_name
    marker = json.loads((run_dir / "COMPLETED.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if marker.get("status") != "complete":
        raise RuntimeError("incomplete run: %s" % run_dir)
    if manifest.get("protocol_version") != VERSION:
        raise RuntimeError("protocol mismatch: %s" % run_dir)
    raw = np.load(run_dir / "evaluation_raw.npz")
    for key in raw.files:
        if not np.all(np.isfinite(np.asarray(raw[key], dtype=np.float64))):
            raise FloatingPointError("non-finite %s in %s" % (key, run_dir))
    return run_dir, manifest, raw


def validate_structural(seed: int) -> dict:
    runs = {}
    common_actual = None
    for mode in ("pure", "forecast", "full"):
        for fallback in (True, False):
            suffix = "" if fallback else "_no_fallback"
            name = "randomoffload_%s%s_seed_%d" % (mode, suffix, seed)
            run_dir, manifest, raw = load_run("structural", name)
            actual = np.asarray(raw["input_actual_demand"], dtype=float)
            executed = np.asarray(raw["mean_origin_workload"], dtype=float)
            if not np.allclose(executed, actual, rtol=0.0, atol=1e-8):
                raise AssertionError("execution demand is not period aligned: %s" % name)
            if common_actual is None:
                common_actual = actual
            elif not np.allclose(
                common_actual, actual, rtol=0.0, atol=2e-5
            ):
                raise AssertionError("arms do not share identical held-out demand")

            fallback_ratio = np.asarray(raw["fallback_ratio"], dtype=float)
            overload = np.asarray(raw["overload_frequency"], dtype=float)
            if not fallback and not np.allclose(fallback_ratio, 0.0):
                raise AssertionError("disabled fallback still changes actions: %s" % name)
            if fallback and float(np.mean(fallback_ratio)) <= 0.0:
                raise AssertionError("enabled fallback never activates: %s" % name)

            active = np.asarray(raw["mean_edge_capacity"], dtype=float)
            if mode == "pure":
                expected = np.full_like(active, manifest["fixed_edge_capacity"])
            elif mode == "forecast":
                expected = np.asarray(raw["input_forecast_capacity"], dtype=float)
            else:
                expected = np.asarray(raw["input_mc_capacity"], dtype=float)
            if not np.allclose(active, expected, rtol=0.0, atol=1e-8):
                raise AssertionError("wrong active capacity schedule: %s" % name)
            runs[name] = {
                "directory": str(run_dir),
                "fallback_ratio": float(np.mean(fallback_ratio)),
                "overload_frequency": float(np.mean(overload)),
                "mean_edge_capacity": float(np.mean(active)),
            }

    experiment = "%s_structural" % VERSION
    cache = np.load(
        ROOT / "results" / "protocol_v4" / "structural" /
        experiment / "provisioning_inputs.npz"
    )
    split = int(np.asarray(cache["split_index"]).item())
    fixed = float(np.asarray(cache["fixed_capacity"]).item())
    for key in ("forecast_capacity", "provisioning"):
        values = np.asarray(cache[key], dtype=float)
        for segment in (values[:split], values[split:]):
            if not np.isclose(np.mean(segment), fixed, rtol=0.0, atol=1e-4):
                raise AssertionError("unequal segment budget for %s" % key)
    return {
        "status": "pass",
        "phase": "structural",
        "equal_segment_mean_capacity": fixed,
        "runs": runs,
    }


def validate_learner_smoke(seed: int) -> dict:
    runs = {}
    for algo in ("maddpg", "mappo"):
        name = "%s_full_seed_%d" % (algo, seed)
        run_dir, manifest, raw = load_run("learner-smoke", name)
        if manifest.get("reward_scale") != 10.0:
            raise AssertionError("unexpected reward divisor: %s" % name)
        with (run_dir / "loss_data.pkl").open("rb") as stream:
            losses = np.asarray(pickle.load(stream), dtype=np.float64)
        if len(losses) == 0 or not np.all(np.isfinite(losses)):
            raise FloatingPointError("missing or non-finite losses: %s" % name)
        runs[name] = {
            "directory": str(run_dir),
            "loss_updates": int(len(losses)),
            "loss_min": float(np.min(losses)),
            "loss_max": float(np.max(losses)),
            "held_out_reward": float(np.mean(raw["reward"])),
        }
    return {"status": "pass", "phase": "learner-smoke", "runs": runs}


def main() -> None:
    args = parse_args()
    if args.phase == "structural":
        report = validate_structural(args.seed)
    else:
        report = validate_learner_smoke(args.seed)
    experiment = "%s_%s" % (VERSION, args.phase.replace("-", "_"))
    destination = (
        ROOT / "results" / "protocol_v4" / args.phase /
        experiment / "validation_report.json"
    )
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
