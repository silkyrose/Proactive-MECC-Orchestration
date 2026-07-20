"""Build the frozen, time-aligned provisioning inputs used by formal reruns.

The released raw demand series is first converted to a causal macro-timescale
series.  Ridge AR(24) is fitted strictly before the final 288 target periods.
Each target-period forecast is one-step-ahead: it may use observed demand up
to t-1, but never demand at t.  The same target-period demand then scales the
trace-derived workflow composition executed by the simulator.

The downstream fixed, deterministic-forecast, and Forecast+MC schedules are
mean-budget matched separately on the 144-period training and held-out
segments.  The raw (unmatched) Monte Carlo newsvendor output is retained for
the separate provisioning-layer analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


PROTOCOL_VERSION = "aligned_equal_budget_v4"


@dataclass(frozen=True)
class ProtocolInputs:
    actual_demand: np.ndarray
    forecast_demand: np.ndarray
    raw_mc_capacity: np.ndarray
    forecast_capacity: np.ndarray
    mc_capacity: np.ndarray
    fixed_capacity: float
    split_index: int
    metadata: Dict[str, object]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            protocol_version=np.asarray(PROTOCOL_VERSION),
            actual_demand=self.actual_demand.astype(np.float64),
            forecast=self.forecast_demand.astype(np.float64),
            raw_mc_capacity=self.raw_mc_capacity.astype(np.float64),
            forecast_capacity=self.forecast_capacity.astype(np.float64),
            provisioning=self.mc_capacity.astype(np.float64),
            fixed_capacity=np.asarray(self.fixed_capacity, dtype=np.float64),
            split_index=np.asarray(self.split_index, dtype=np.int32),
            metadata_json=np.asarray(
                json.dumps(self.metadata, ensure_ascii=False, sort_keys=True)
            ),
        )


def _ridge_coefficients(series: np.ndarray, lag: int) -> np.ndarray:
    design = []
    targets = []
    for index in range(lag, len(series)):
        design.append(np.r_[1.0, series[index - lag:index]])
        targets.append(series[index])
    design = np.asarray(design, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(design) <= lag:
        raise ValueError("insufficient pre-target history for ridge AR fit")
    penalty = 1e-3 * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(
        design.T.dot(design) + penalty,
        design.T.dot(targets),
    )


def _walk_forward_forecast(
    history: np.ndarray,
    targets: np.ndarray,
    coefficients: np.ndarray,
    lag: int,
    upper: float,
) -> np.ndarray:
    observed = history.astype(float).tolist()
    predictions = []
    for actual in targets:
        features = np.r_[1.0, np.asarray(observed[-lag:], dtype=np.float64)]
        prediction = float(np.dot(features, coefficients))
        predictions.append(float(np.clip(prediction, 0.1, upper)))
        # Only past observed demand is available to the next period.
        observed.append(float(actual))
    return np.asarray(predictions, dtype=np.float64)


def _match_segment_means(
    values: np.ndarray,
    target_mean: float,
    split_index: int,
    ceiling: float,
) -> np.ndarray:
    matched = np.asarray(values, dtype=np.float64).copy()
    for segment in (slice(0, split_index), slice(split_index, len(values))):
        source = matched[segment].copy()
        segment_mean = float(np.mean(source))
        if segment_mean <= 0:
            raise ValueError("capacity segment has nonpositive mean")
        # Solve for a scale after clipping, rather than scaling once and
        # silently losing equal-budget matching at a capacity boundary.
        low = 0.0
        high = max(target_mean / segment_mean, 1.0)
        while float(np.mean(np.clip(source * high, 1.0, ceiling))) < target_mean:
            high *= 2.0
        for _ in range(80):
            midpoint = 0.5 * (low + high)
            candidate_mean = float(np.mean(np.clip(
                source * midpoint, 1.0, ceiling
            )))
            if candidate_mean < target_mean:
                low = midpoint
            else:
                high = midpoint
        matched[segment] = np.clip(source * high, 1.0, ceiling)
        if not np.isclose(
            float(np.mean(matched[segment])), target_mean,
            rtol=0.0, atol=1e-8,
        ):
            raise ValueError("unable to satisfy the segment capacity budget")
    return matched


def build_protocol_inputs(
    demand_path: Path,
    *,
    periods: int = 288,
    lag: int = 24,
    macro_window: int = 6,
    mc_samples: int = 2000,
    mc_seed: int = 20260719,
    edge_capacity_ceiling: float = 1500.0,
) -> ProtocolInputs:
    table = pd.read_csv(demand_path)
    if table.shape[1] < 2:
        raise ValueError("demand input must contain an index and a load column")
    raw = (
        pd.to_numeric(table.iloc[:, 1], errors="coerce")
        .interpolate()
        .bfill()
        .ffill()
        .to_numpy(dtype=np.float64)
    )
    if macro_window < 1:
        raise ValueError("macro_window must be positive")
    macro = (
        pd.Series(raw)
        .rolling(window=macro_window, min_periods=macro_window)
        .mean()
        .dropna()
        .to_numpy(dtype=np.float64)
    )
    if len(macro) <= periods + 2 * lag:
        raise ValueError("demand series is too short for the frozen split")

    history = macro[:-periods]
    actual = macro[-periods:]
    coefficients = _ridge_coefficients(history, lag)
    forecast = _walk_forward_forecast(
        history,
        actual,
        coefficients,
        lag,
        upper=2.0 * float(np.max(history)),
    )

    rng = np.random.RandomState(mc_seed)
    critical_fractile = 29.0 / 30.0
    raw_mc = []
    for expected_load in forecast:
        samples = rng.poisson(expected_load, size=mc_samples)
        raw_mc.append(max(
            1,
            int(np.ceil(np.quantile(samples, critical_fractile))),
        ))
    raw_mc = np.asarray(raw_mc, dtype=np.float64)

    split_index = periods // 2
    fixed_capacity = float(np.mean(raw_mc[:split_index]))
    forecast_capacity = _match_segment_means(
        forecast,
        fixed_capacity,
        split_index,
        edge_capacity_ceiling,
    )
    mc_capacity = _match_segment_means(
        raw_mc,
        fixed_capacity,
        split_index,
        edge_capacity_ceiling,
    )

    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "demand_source": str(demand_path),
        "raw_rows": int(len(raw)),
        "causal_macro_window": int(macro_window),
        "forecast_model": "ridge AR(%d), fixed pre-target fit" % lag,
        "forecast_evaluation": "walk-forward one-step, actual demand through t-1 only",
        "target_periods": int(periods),
        "training_periods": int(split_index),
        "held_out_periods": int(periods - split_index),
        "mc_samples": int(mc_samples),
        "mc_seed": int(mc_seed),
        "critical_fractile": float(critical_fractile),
        "edge_capacity_ceiling": float(edge_capacity_ceiling),
        "fixed_capacity": fixed_capacity,
        "capacity_budget_rule": (
            "forecast and MC schedules are mean-matched to the fixed capacity "
            "within each 144-period segment"
        ),
        "actual_demand_mean_train": float(np.mean(actual[:split_index])),
        "actual_demand_mean_held_out": float(np.mean(actual[split_index:])),
        "forecast_mae_held_out": float(np.mean(
            np.abs(actual[split_index:] - forecast[split_index:])
        )),
        "forecast_correlation_held_out": float(np.corrcoef(
            actual[split_index:],
            forecast[split_index:],
        )[0, 1]),
    }
    return ProtocolInputs(
        actual_demand=actual,
        forecast_demand=forecast,
        raw_mc_capacity=raw_mc,
        forecast_capacity=forecast_capacity,
        mc_capacity=mc_capacity,
        fixed_capacity=fixed_capacity,
        split_index=split_index,
        metadata=metadata,
    )


def load_protocol_inputs(path: Path) -> ProtocolInputs:
    cached = np.load(path, allow_pickle=False)
    version = str(np.asarray(cached["protocol_version"]).item())
    if version != PROTOCOL_VERSION:
        raise ValueError(
            "incompatible provisioning cache %s (found %s, expected %s)"
            % (path, version, PROTOCOL_VERSION)
        )
    actual = np.asarray(cached["actual_demand"], dtype=np.float64)
    forecast = np.asarray(cached["forecast"], dtype=np.float64)
    raw_mc = np.asarray(cached["raw_mc_capacity"], dtype=np.float64)
    forecast_capacity = np.asarray(
        cached["forecast_capacity"], dtype=np.float64
    )
    mc_capacity = np.asarray(cached["provisioning"], dtype=np.float64)
    fixed_capacity = float(np.asarray(cached["fixed_capacity"]).item())
    split_index = int(np.asarray(cached["split_index"]).item())
    metadata = {"protocol_version": version, "loaded_from": str(path)}
    if "metadata_json" in cached.files:
        metadata = json.loads(str(np.asarray(cached["metadata_json"]).item()))
        metadata["loaded_from"] = str(path)
    return ProtocolInputs(
        actual_demand=actual,
        forecast_demand=forecast,
        raw_mc_capacity=raw_mc,
        forecast_capacity=forecast_capacity,
        mc_capacity=mc_capacity,
        fixed_capacity=fixed_capacity,
        split_index=split_index,
        metadata=metadata,
    )
