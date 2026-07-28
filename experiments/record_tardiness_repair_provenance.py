#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Create a reproducibility/provenance record for the repaired tardiness curves.

This script verifies that every repaired tardiness.pkl exactly matches the
TardyPen values recoverable from the original run.log at the canonical save
boundaries. It then writes new audit artifacts under:

    <plots-dir>/reproducibility/

It never modifies training runs, logs, manifests, COMPLETED.json files,
checkpoints, or metric pickle files. Existing reproducibility audit files are
left untouched; only the specifically named tardiness-repair provenance files
are created or atomically refreshed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import pickle
import platform
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


REPORTING_REVISION = "tardiness-curve-repair-v40.1"
DEFAULT_PROTOCOL = "reviewer-complete-eft-v40"
DEFAULT_EXPECTED_RUNS = 53

FLOAT_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
EPISODE_RE = re.compile(r"\bepisodes:\s*(\d+)\b", re.IGNORECASE)
TARDY_RE = re.compile(
    rf"\bTardyPen:\s*({FLOAT_PATTERN})\b",
    re.IGNORECASE,
)
SEED_RE = re.compile(r"_seed_(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify repaired tardiness.pkl files and create a reproducibility "
            "record without changing any training artifact."
        )
    )
    parser.add_argument(
        "--plots-dir",
        default="./learning_curves/",
        help="Experiment root containing the completed training directories.",
    )
    parser.add_argument(
        "--repair-script",
        default="./repair_tardiness_from_logs.py",
        help="Repair script whose SHA-256 will be recorded.",
    )
    parser.add_argument(
        "--protocol",
        default=DEFAULT_PROTOCOL,
        help="Required experiment_protocol_version.",
    )
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=DEFAULT_EXPECTED_RUNS,
        help="Required number of completed training runs; 0 disables the check.",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated case IDs.",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seeds.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify all repaired files but do not write provenance outputs.",
    )
    return parser.parse_args()


def parse_csv_strings(text: Optional[str]) -> Optional[Set[str]]:
    if text is None:
        return None
    result = {item.strip() for item in text.split(",") if item.strip()}
    if not result:
        raise ValueError("--only contains no case IDs")
    return result


def parse_csv_ints(text: Optional[str]) -> Optional[Set[int]]:
    if text is None:
        return None
    result = {int(item.strip()) for item in text.split(",") if item.strip()}
    if not result:
        raise ValueError("--seeds contains no values")
    return result


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    except OSError as exc:
        raise ValueError(f"Cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def load_pickle_vector(path: Path) -> Tuple[float, ...]:
    try:
        with path.open("rb") as stream:
            raw = pickle.load(stream)
    except (OSError, EOFError, pickle.PickleError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read pickle {path}: {exc}") from exc

    try:
        values = tuple(float(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric pickle vector: {path}") from exc

    if not values:
        raise ValueError(f"Empty metric vector: {path}")
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError(f"Invalid tardiness values: {path}")
    return values


def extract_log_values(log_path: Path) -> Dict[int, float]:
    values: Dict[int, float] = {}
    current_episode: Optional[int] = None

    try:
        stream = log_path.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValueError(f"Cannot open {log_path}: {exc}") from exc

    with stream:
        for line_number, line in enumerate(stream, start=1):
            episode_match = EPISODE_RE.search(line)
            if episode_match:
                current_episode = int(episode_match.group(1))

            tardy_match = TARDY_RE.search(line)
            if not tardy_match:
                continue

            if current_episode is None:
                raise ValueError(
                    f"{log_path}:{line_number}: TardyPen appears before episodes"
                )

            value = float(tardy_match.group(1))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{log_path}:{line_number}: invalid TardyPen={value!r}"
                )
            values[current_episode] = value

    return values


def seed_from_manifest(run_dir: Path, manifest: dict) -> int:
    if "seed" in manifest:
        return int(manifest["seed"])
    match = SEED_RE.search(run_dir.name)
    if not match:
        raise ValueError(f"Cannot infer seed: {run_dir}")
    return int(match.group(1))


def discover_training_runs(
    plots_dir: Path,
    protocol: str,
    only_cases: Optional[Set[str]],
    only_seeds: Optional[Set[int]],
) -> List[Tuple[Path, dict, dict, str, int]]:
    results: List[Tuple[Path, dict, dict, str, int]] = []

    for manifest_path in sorted(plots_dir.rglob("manifest.json")):
        run_dir = manifest_path.parent
        completed_path = run_dir / "COMPLETED.json"
        if not completed_path.is_file():
            continue

        manifest = read_json(manifest_path)
        completed = read_json(completed_path)

        if bool(manifest.get("evaluation_only", False)):
            continue
        if completed.get("status") != "completed":
            continue
        if protocol and manifest.get("experiment_protocol_version") != protocol:
            continue

        case_id = run_dir.parent.name
        seed = seed_from_manifest(run_dir, manifest)

        if only_cases is not None and case_id not in only_cases:
            continue
        if only_seeds is not None and seed not in only_seeds:
            continue

        results.append((run_dir, manifest, completed, case_id, seed))

    return results


def relative_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def atomic_write_text(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def write_csv_atomic(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict],
) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        os.replace(temp, path)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def main() -> int:
    args = parse_args()
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    repair_script = Path(args.repair_script).expanduser().resolve()

    if not plots_dir.is_dir():
        print(f"ERROR: plots directory not found: {plots_dir}")
        return 2
    if not repair_script.is_file():
        print(f"ERROR: repair script not found: {repair_script}")
        return 2

    try:
        only_cases = parse_csv_strings(args.only)
        only_seeds = parse_csv_ints(args.seeds)

        runs = discover_training_runs(
            plots_dir=plots_dir,
            protocol=str(args.protocol).strip(),
            only_cases=only_cases,
            only_seeds=only_seeds,
        )

        if not runs:
            raise ValueError("No matching completed training runs found")
        if int(args.expected_runs) > 0 and len(runs) != int(args.expected_runs):
            raise ValueError(
                f"Run count mismatch: found={len(runs)}, "
                f"expected={int(args.expected_runs)}"
            )

        run_records: List[dict] = []
        point_rows: List[dict] = []
        failures: List[str] = []

        for run_dir, manifest, completed, case_id, seed in runs:
            try:
                num_episodes = int(manifest.get("num_episodes", 0))
                save_rate = int(manifest.get("save_rate", 0))
                if num_episodes <= 0 or save_rate <= 0:
                    raise ValueError(
                        f"invalid num_episodes/save_rate: "
                        f"{num_episodes}/{save_rate}"
                    )

                expected_episodes = tuple(
                    range(save_rate, num_episodes + 1, save_rate)
                )
                log_path = run_dir / "run.log"
                tardiness_path = run_dir / "tardiness.pkl"
                manifest_path = run_dir / "manifest.json"
                completed_path = run_dir / "COMPLETED.json"

                for required in (
                    log_path,
                    tardiness_path,
                    manifest_path,
                    completed_path,
                ):
                    if not required.is_file():
                        raise ValueError(f"missing required file: {required.name}")

                logged_by_episode = extract_log_values(log_path)
                repaired_values = load_pickle_vector(tardiness_path)

                if len(repaired_values) != len(expected_episodes):
                    raise ValueError(
                        f"point count mismatch: pickle={len(repaired_values)}, "
                        f"expected={len(expected_episodes)}"
                    )

                recovered_values: List[float] = []
                for episode in expected_episodes:
                    if episode not in logged_by_episode:
                        raise ValueError(
                            f"run.log missing TardyPen at episode {episode}"
                        )
                    recovered_values.append(logged_by_episode[episode])

                mismatches = [
                    (index, expected_episodes[index], repaired_values[index],
                     recovered_values[index])
                    for index in range(len(repaired_values))
                    if not math.isclose(
                        repaired_values[index],
                        recovered_values[index],
                        rel_tol=0.0,
                        abs_tol=1e-15,
                    )
                ]
                if mismatches:
                    first = mismatches[0]
                    raise ValueError(
                        "tardiness.pkl does not match run.log: "
                        f"index={first[0]}, episode={first[1]}, "
                        f"pickle={first[2]!r}, log={first[3]!r}, "
                        f"mismatches={len(mismatches)}"
                    )

                relative_run = relative_posix(run_dir, plots_dir)
                record = {
                    "case_id": case_id,
                    "seed": seed,
                    "run_directory": relative_run,
                    "algo": manifest.get("algo"),
                    "mode": manifest.get("mode"),
                    "scheduler": manifest.get("scheduler"),
                    "training_protocol": manifest.get(
                        "experiment_protocol_version"
                    ),
                    "num_episodes": num_episodes,
                    "save_rate": save_rate,
                    "point_count": len(repaired_values),
                    "first_episode": expected_episodes[0],
                    "last_episode": expected_episodes[-1],
                    "minimum": min(repaired_values),
                    "maximum": max(repaired_values),
                    "mean": sum(repaired_values) / len(repaired_values),
                    "source_log": relative_posix(log_path, plots_dir),
                    "source_log_sha256": sha256_file(log_path),
                    "manifest_sha256": sha256_file(manifest_path),
                    "completed_sha256": sha256_file(completed_path),
                    "repaired_artifact": relative_posix(
                        tardiness_path, plots_dir
                    ),
                    "repaired_artifact_sha256": sha256_file(tardiness_path),
                    "episodes": list(expected_episodes),
                    "values": list(repaired_values),
                    "verification": "exact_match_to_logged_TardyPen",
                }
                run_records.append(record)

                for episode, value in zip(expected_episodes, repaired_values):
                    point_rows.append({
                        "case_id": case_id,
                        "seed": seed,
                        "episode": episode,
                        "tardiness_penalty": format(value, ".17g"),
                        "run_directory": relative_run,
                        "source": "run.log:TardyPen",
                    })

                print(
                    f"VERIFIED: {case_id} seed={seed} "
                    f"points={len(repaired_values)} "
                    f"range=[{min(repaired_values):.6g}, "
                    f"{max(repaired_values):.6g}]"
                )

            except (ValueError, OSError) as exc:
                failures.append(f"{case_id} seed={seed}: {exc}")

        if failures:
            print(
                "ERROR: reproducibility verification failed; "
                "no provenance files were written."
            )
            for failure in failures:
                print(f"  - {failure}")
            return 1

        run_records.sort(key=lambda item: (item["case_id"], item["seed"]))
        point_rows.sort(
            key=lambda item: (
                item["case_id"],
                int(item["seed"]),
                int(item["episode"]),
            )
        )

        digest_inputs = [
            {
                "case_id": record["case_id"],
                "seed": record["seed"],
                "source_log_sha256": record["source_log_sha256"],
                "repaired_artifact_sha256":
                    record["repaired_artifact_sha256"],
            }
            for record in run_records
        ]
        aggregate_sha256 = hashlib.sha256(
            canonical_json_bytes(digest_inputs)
        ).hexdigest()

        provenance = {
            "schema_version": 1,
            "record_type": "post_hoc_metric_artifact_repair",
            "reporting_revision": REPORTING_REVISION,
            "created_at": dt.datetime.now(
                dt.timezone.utc
            ).isoformat(timespec="seconds"),
            "training_protocol": str(args.protocol).strip(),
            "status": "verified",
            "scope": {
                "completed_training_runs": len(run_records),
                "curve_points": len(point_rows),
                "expected_runs": int(args.expected_runs),
            },
            "correction": {
                "artifact": "tardiness.pkl",
                "reason": (
                    "The original training-curve exporter read an unmaintained "
                    "info['tardiness'] field, producing zero-valued curves."
                ),
                "recovery_source": (
                    "The original per-run run.log entries labelled TardyPen."
                ),
                "metric_semantics": (
                    "Reward-side soft-deadline tardiness penalty averaged over "
                    "the save window; this is not raw tardiness in milliseconds."
                ),
                "log_numeric_precision": (
                    "Three decimal places, inherited from the original "
                    "TardyPen console formatting."
                ),
                "x_axis": (
                    "Canonical training save boundaries from save_rate through "
                    "num_episodes."
                ),
                "method": (
                    "Parse episode/TardyPen pairs from run.log, align them to "
                    "manifest save boundaries, and atomically reconstruct the "
                    "one-dimensional tardiness.pkl vector."
                ),
                "original_pre_repair_pickle_sha256_available": False,
                "original_pre_repair_pickle_note": (
                    "The old files were replaced before this provenance record "
                    "was generated; their prior hashes are therefore not claimed."
                ),
            },
            "immutability": {
                "training_reexecuted": False,
                "checkpoints_modified": False,
                "run_logs_modified": False,
                "manifests_modified": False,
                "completed_markers_modified": False,
                "other_metric_pickles_modified": False,
                "directory_structure_modified": False,
            },
            "repair_implementation": {
                "script_path": repair_script.as_posix(),
                "script_sha256": sha256_file(repair_script),
            },
            "verification": {
                "criterion": (
                    "Every repaired pickle value must exactly equal the "
                    "corresponding TardyPen value parsed from the same run.log."
                ),
                "absolute_tolerance": 1e-15,
                "all_runs_passed": True,
                "aggregate_run_artifact_sha256": aggregate_sha256,
            },
            "runtime": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "executable": Path(sys.executable).as_posix(),
            },
            "runs": run_records,
        }

        print(
            f"Verified {len(run_records)} runs and "
            f"{len(point_rows)} curve points."
        )
        print(f"Aggregate provenance digest: {aggregate_sha256}")

        if args.verify_only:
            print("Verify-only mode complete; no provenance files were written.")
            return 0

        repro_dir = plots_dir / "reproducibility"
        repro_dir.mkdir(parents=True, exist_ok=True)

        json_path = repro_dir / (
            REPORTING_REVISION.replace("-", "_") + ".json"
        )
        summary_csv_path = repro_dir / (
            REPORTING_REVISION.replace("-", "_") + "_runs.csv"
        )
        points_csv_path = repro_dir / (
            REPORTING_REVISION.replace("-", "_") + "_points.csv"
        )
        checksums_path = repro_dir / (
            REPORTING_REVISION.replace("-", "_") + "_SHA256SUMS.txt"
        )

        atomic_write_text(
            json_path,
            json.dumps(
                provenance,
                indent=2,
                ensure_ascii=False,
            ) + "\n",
        )

        summary_fields = [
            "case_id",
            "seed",
            "run_directory",
            "algo",
            "mode",
            "scheduler",
            "training_protocol",
            "num_episodes",
            "save_rate",
            "point_count",
            "first_episode",
            "last_episode",
            "minimum",
            "maximum",
            "mean",
            "source_log_sha256",
            "repaired_artifact_sha256",
            "verification",
        ]
        summary_rows = [
            {key: record.get(key, "") for key in summary_fields}
            for record in run_records
        ]
        write_csv_atomic(summary_csv_path, summary_fields, summary_rows)

        point_fields = [
            "case_id",
            "seed",
            "episode",
            "tardiness_penalty",
            "run_directory",
            "source",
        ]
        write_csv_atomic(points_csv_path, point_fields, point_rows)

        checksum_lines = [
            f"{sha256_file(json_path)}  {json_path.name}",
            f"{sha256_file(summary_csv_path)}  {summary_csv_path.name}",
            f"{sha256_file(points_csv_path)}  {points_csv_path.name}",
            f"{sha256_file(repair_script)}  {repair_script.name}",
            (
                f"{aggregate_sha256}  "
                "aggregate(source_log+tardiness_pickle)_digest"
            ),
        ]
        atomic_write_text(
            checksums_path,
            "\n".join(checksum_lines) + "\n",
        )

        print("Reproducibility repair record created:")
        print(f"  {json_path}")
        print(f"  {summary_csv_path}")
        print(f"  {points_csv_path}")
        print(f"  {checksums_path}")
        print(
            "Existing reproducibility audit files and all training artifacts "
            "were left unchanged."
        )
        return 0

    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())