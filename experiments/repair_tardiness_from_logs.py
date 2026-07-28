#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rebuild training-curve tardiness.pkl files from the existing run.log files.

The recovered metric is the reward-side soft-deadline penalty printed as:

    TardyPen: <value>

This script:
  * does not retrain any model;
  * does not modify run.log, manifest.json, COMPLETED.json, or checkpoints;
  * preserves the existing experiment directory structure;
  * validates every selected run before writing anything;
  * atomically replaces only tardiness.pkl.

The current v40 reviewer pipeline contains 53 completed training runs:
50 core runs plus 3 no-fallback diagnostic runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


DEFAULT_PROTOCOL = "reviewer-complete-eft-v40"
DEFAULT_EXPECTED_RUNS = 53

FLOAT_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
EPISODE_RE = re.compile(r"\bepisodes:\s*(\d+)\b", re.IGNORECASE)
TARDY_RE = re.compile(
    rf"\bTardyPen:\s*({FLOAT_PATTERN})\b",
    re.IGNORECASE,
)
SEED_RE = re.compile(r"_seed_(\d+)$")


@dataclass(frozen=True)
class RepairPlan:
    run_dir: Path
    case_id: str
    seed: int
    expected_episodes: Tuple[int, ...]
    values: Tuple[float, ...]
    target_path: Path
    old_values: Optional[Tuple[float, ...]]

    @property
    def changed(self) -> bool:
        if self.old_values is None:
            return True
        if len(self.old_values) != len(self.values):
            return True
        return any(
            not math.isclose(old, new, rel_tol=0.0, abs_tol=1e-15)
            for old, new in zip(self.old_values, self.values)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild tardiness.pkl training curves from TardyPen values "
            "already recorded in each completed run.log."
        )
    )
    parser.add_argument(
        "--plots-dir",
        default="./learning_curves/",
        help="Experiment root containing case/run directories.",
    )
    parser.add_argument(
        "--protocol",
        default=DEFAULT_PROTOCOL,
        help=(
            "Only process manifests with this experiment_protocol_version. "
            "Use an empty string to disable protocol filtering."
        ),
    )
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=DEFAULT_EXPECTED_RUNS,
        help=(
            "Require this many completed training runs before writing. "
            "Use 0 to disable the count check."
        ),
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated case IDs.",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seed list.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the repair plan without writing files.",
    )
    return parser.parse_args()


def parse_csv_strings(text: Optional[str]) -> Optional[Set[str]]:
    if text is None:
        return None
    values = {item.strip() for item in text.split(",") if item.strip()}
    if not values:
        raise ValueError("--only did not contain any case IDs")
    return values


def parse_csv_ints(text: Optional[str]) -> Optional[Set[int]]:
    if text is None:
        return None
    values = {int(item.strip()) for item in text.split(",") if item.strip()}
    if not values:
        raise ValueError("--seeds did not contain any values")
    return values


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def seed_from_run(run_dir: Path, manifest: dict) -> int:
    if "seed" in manifest:
        return int(manifest["seed"])
    match = SEED_RE.search(run_dir.name)
    if not match:
        raise ValueError(f"Cannot determine seed from {run_dir}")
    return int(match.group(1))


def is_completed_training_run(
    run_dir: Path,
    manifest: dict,
    protocol: str,
) -> bool:
    completed_path = run_dir / "COMPLETED.json"
    if not completed_path.is_file():
        return False

    completed = read_json(completed_path)
    if completed.get("status") != "completed":
        return False

    if bool(manifest.get("evaluation_only", False)):
        return False

    if protocol:
        if manifest.get("experiment_protocol_version") != protocol:
            return False

    return True


def discover_runs(
    plots_dir: Path,
    protocol: str,
    only_cases: Optional[Set[str]],
    only_seeds: Optional[Set[int]],
) -> List[Tuple[Path, dict, str, int]]:
    discovered: List[Tuple[Path, dict, str, int]] = []

    for manifest_path in sorted(plots_dir.rglob("manifest.json")):
        run_dir = manifest_path.parent
        manifest = read_json(manifest_path)

        if not is_completed_training_run(run_dir, manifest, protocol):
            continue

        case_id = run_dir.parent.name
        seed = seed_from_run(run_dir, manifest)

        if only_cases is not None and case_id not in only_cases:
            continue
        if only_seeds is not None and seed not in only_seeds:
            continue

        discovered.append((run_dir, manifest, case_id, seed))

    return discovered


def extract_tardy_penalties(
    log_path: Path,
) -> Dict[int, float]:
    """
    Pair each REWARD-line TardyPen with the most recent compact
    'episodes: N' line.

    run.log is opened in write mode by train.py, so a completed run normally
    contains one entry per save boundary. Using a dictionary still makes the
    parser deterministic if a duplicated episode appears.
    """
    by_episode: Dict[int, float] = {}
    last_episode: Optional[int] = None

    try:
        stream = log_path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise ValueError(f"Cannot open {log_path}: {exc}") from exc

    with stream:
        for line_number, line in enumerate(stream, start=1):
            episode_match = EPISODE_RE.search(line)
            if episode_match:
                last_episode = int(episode_match.group(1))

            tardy_match = TARDY_RE.search(line)
            if not tardy_match:
                continue

            if last_episode is None:
                raise ValueError(
                    f"{log_path}:{line_number}: found TardyPen before "
                    "any 'episodes:' record"
                )

            value = float(tardy_match.group(1))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{log_path}:{line_number}: invalid TardyPen={value!r}"
                )

            by_episode[last_episode] = value

    return by_episode


def load_existing_pickle(path: Path) -> Optional[Tuple[float, ...]]:
    if not path.is_file():
        return None

    try:
        with path.open("rb") as stream:
            raw = pickle.load(stream)
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError, TypeError):
        return None

    try:
        values = tuple(float(item) for item in raw)
    except (TypeError, ValueError):
        return None

    if not all(math.isfinite(item) for item in values):
        return None
    return values


def build_plan(
    run_dir: Path,
    manifest: dict,
    case_id: str,
    seed: int,
) -> RepairPlan:
    num_episodes = int(manifest.get("num_episodes", 0))
    save_rate = int(manifest.get("save_rate", 0))

    if num_episodes <= 0:
        raise ValueError(f"{run_dir}: invalid num_episodes={num_episodes}")
    if save_rate <= 0:
        raise ValueError(f"{run_dir}: invalid save_rate={save_rate}")

    expected_episodes = tuple(
        range(save_rate, num_episodes + 1, save_rate)
    )
    if not expected_episodes:
        raise ValueError(
            f"{run_dir}: no save boundary for "
            f"num_episodes={num_episodes}, save_rate={save_rate}"
        )

    log_path = run_dir / "run.log"
    if not log_path.is_file():
        raise ValueError(f"{run_dir}: missing run.log")

    by_episode = extract_tardy_penalties(log_path)
    missing = [
        episode
        for episode in expected_episodes
        if episode not in by_episode
    ]
    extra = sorted(
        episode
        for episode in by_episode
        if episode not in set(expected_episodes)
    )

    if missing:
        preview = ", ".join(str(item) for item in missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(
            f"{run_dir}: missing {len(missing)} TardyPen save points "
            f"(episodes {preview}{suffix})"
        )

    # Extra entries are not used. They can come from nonstandard diagnostics,
    # while the canonical curve remains aligned to manifest save boundaries.
    if extra:
        print(
            "WARNING: ignoring noncanonical TardyPen episodes in "
            f"{run_dir}: {extra}"
        )

    values = tuple(by_episode[episode] for episode in expected_episodes)
    target_path = run_dir / "tardiness.pkl"
    old_values = load_existing_pickle(target_path)

    return RepairPlan(
        run_dir=run_dir,
        case_id=case_id,
        seed=seed,
        expected_episodes=expected_episodes,
        values=values,
        target_path=target_path,
        old_values=old_values,
    )


def atomic_pickle_write(path: Path, values: Sequence[float]) -> None:
    temp_path = path.with_name(path.name + ".repair_tmp")
    try:
        with temp_path.open("wb") as stream:
            pickle.dump(list(values), stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def format_range(values: Sequence[float]) -> str:
    return f"[{min(values):.6g}, {max(values):.6g}]"


def main() -> int:
    args = parse_args()
    plots_dir = Path(args.plots_dir).expanduser().resolve()

    if not plots_dir.is_dir():
        print(f"ERROR: plots directory not found: {plots_dir}")
        return 2

    try:
        only_cases = parse_csv_strings(args.only)
        only_seeds = parse_csv_ints(args.seeds)

        runs = discover_runs(
            plots_dir=plots_dir,
            protocol=str(args.protocol).strip(),
            only_cases=only_cases,
            only_seeds=only_seeds,
        )

        if not runs:
            raise ValueError(
                "No matching completed training runs were found."
            )

        if int(args.expected_runs) > 0 and len(runs) != int(args.expected_runs):
            raise ValueError(
                "Completed training-run count mismatch: "
                f"found={len(runs)}, expected={int(args.expected_runs)}. "
                "No files were changed."
            )

        # Full preflight: construct every plan before writing any file.
        plans: List[RepairPlan] = []
        errors: List[str] = []

        for run_dir, manifest, case_id, seed in runs:
            try:
                plans.append(
                    build_plan(
                        run_dir=run_dir,
                        manifest=manifest,
                        case_id=case_id,
                        seed=seed,
                    )
                )
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            print("ERROR: preflight failed; no tardiness.pkl files were changed.")
            for error in errors:
                print(f"  - {error}")
            return 1

        changed_count = sum(plan.changed for plan in plans)
        print(
            f"Validated {len(plans)} completed training runs; "
            f"{changed_count} tardiness.pkl file(s) need replacement."
        )

        for plan in plans:
            action = "REPAIR" if plan.changed else "OK"
            old_text = (
                "missing/unreadable"
                if plan.old_values is None
                else format_range(plan.old_values)
            )
            print(
                f"{action}: {plan.case_id} seed={plan.seed} "
                f"points={len(plan.values)} "
                f"episodes={plan.expected_episodes[0]}.."
                f"{plan.expected_episodes[-1]} "
                f"old={old_text} new={format_range(plan.values)}"
            )

        if args.dry_run:
            print("Dry run complete; no files were changed.")
            return 0

        # Because preflight succeeded for every run, writes can now proceed.
        written = 0
        for plan in plans:
            if not plan.changed:
                continue
            atomic_pickle_write(plan.target_path, plan.values)
            written += 1

        print(
            f"Completed: atomically replaced {written} tardiness.pkl file(s)."
        )
        print("Unchanged: run.log, manifest.json, COMPLETED.json, checkpoints, "
              "directory names, and all other metric files.")
        print("Next command:")
        print(f'  {sys.executable} plot_new.py')
        return 0

    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
