#!/usr/bin/env python3
"""Regenerate the retained demand, forecast, and provisioning figure views."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "lambda.csv"
OUTPUT = ROOT / "results" / "figures"


def ridge_forecast(series: np.ndarray, periods: int = 288) -> np.ndarray:
    lag = 24
    design = []
    targets = []
    for index in range(lag, len(series)):
        design.append(np.r_[1.0, series[index - lag:index]])
        targets.append(series[index])
    design = np.asarray(design, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    penalty = 0.001 * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    history = series.astype(float).tolist()
    output = []
    for _ in range(periods):
        prediction = float(np.dot(np.r_[1.0, history[-lag:]], coefficients))
        prediction = float(np.clip(prediction, 0.1, 2.0 * np.max(series)))
        output.append(prediction)
        history.append(prediction)
    return np.asarray(output)


def provisioning(forecast: np.ndarray) -> np.ndarray:
    rng = np.random.RandomState(20260719)
    values = []
    for expected in forecast:
        samples = rng.poisson(expected, size=2000)
        values.append(max(1, int(np.ceil(np.quantile(samples, 29.0 / 30.0)))))
    return np.asarray(values)


def save(fig, name: str) -> None:
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(INPUT)
    series = pd.to_numeric(table.iloc[:, 1], errors="coerce").interpolate().bfill().ffill().to_numpy(float)
    forecast = ridge_forecast(series)
    capacity = provisioning(forecast)

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9})
    fig, axis = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    axis.plot(np.arange(len(series)), series, color="#345995", linewidth=1.0)
    axis.set_xlabel("Released demand-series index")
    axis.set_ylabel("Aggregate demand (instances)")
    axis.grid(True, alpha=0.22)
    save(fig, "lambda")

    fig, axis = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    periods = np.arange(1, len(forecast) + 1)
    axis.plot(periods, forecast, color="#1b998b", linewidth=1.6, label="Ridge-AR(24) forecast")
    axis.axvline(144.5, color="#d1495b", linestyle="--", linewidth=1.2, label="Training / held-out boundary")
    axis.set_xlabel("Provisioning period")
    axis.set_ylabel("Forecast demand (instances)")
    axis.grid(True, alpha=0.22)
    axis.legend(frameon=False)
    save(fig, "predict")

    fig, axis = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    axis.plot(periods[:144], forecast[:144], color="#345995", linewidth=1.5, label="Forecast demand")
    axis.plot(periods[:144], capacity[:144], color="#f18f01", linewidth=1.5, label="MC-selected capacity")
    axis.set_xlabel("Training-input provisioning period")
    axis.set_ylabel("Instance-equivalent units")
    axis.grid(True, alpha=0.22)
    axis.legend(frameon=False)
    save(fig, "provision")

    fig, axis = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    axis.plot(periods, forecast, color="#345995", linewidth=1.4, label="Forecast demand")
    axis.plot(periods, capacity, color="#f18f01", linewidth=1.4, label="MC-selected capacity")
    axis.axvline(144.5, color="#d1495b", linestyle="--", linewidth=1.1, label="Training / held-out boundary")
    axis.set_xlabel("Provisioning period")
    axis.set_ylabel("Instance-equivalent units")
    axis.grid(True, alpha=0.22)
    axis.legend(frameon=False, ncol=2)
    save(fig, "provisioning")


if __name__ == "__main__":
    main()