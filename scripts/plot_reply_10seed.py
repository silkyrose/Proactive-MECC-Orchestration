from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = [
    ("latency", "Simulated latency", "ms", 1000.0, ".3f"),
    ("d1", r"System objective $D_1$", r"$\times 10^{-6}$", 1e6, ".3f"),
    ("deadline_miss_ratio", "Deadline-miss ratio", "%", 100.0, ".2f"),
    ("tardiness", "Tardiness penalty", r"$\times 10^{-3}$", 1000.0, ".3f"),
    ("reward", "Held-out reward", "scaled return", 1.0, ".1f"),
]

GROUP_STYLE = {
    "original_four_methods": {
        "title": "Four-method framework comparison: ten-seed held-out statistics",
        "stem": "reply_original_four_10seed",
        "colors": ["#00A087", "#4DBBD5", "#E64B35", "#F39C12"],
    },
    "supplemental_mechanisms": {
        "title": "Supplementary mechanism intervention: ten-seed held-out statistics",
        "stem": "reply_mechanism_10seed",
        "colors": ["#7F8C8D", "#4DBBD5", "#E67E22", "#E64B35", "#7A5195"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--group",
        choices=["all", *GROUP_STYLE],
        default="all",
    )
    return parser.parse_args()


def draw_group(payload: dict, group_name: str, output_dir: Path) -> None:
    group = payload["groups"][group_name]
    style = GROUP_STYLE[group_name]
    arm_order = group["order"]
    short_labels = group["short_labels"]
    stats = group["arms"]
    colors = style["colors"]

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 14,
        "axes.titlesize": 17,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.0), constrained_layout=False)
    panel_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    y = np.arange(len(arm_order))[::-1]

    for panel, (metric, title, unit, scale, value_format) in zip(panel_axes, METRICS):
        for row, arm in enumerate(arm_order):
            summary = stats[arm][metric]
            mean = float(summary["mean"]) * scale
            sample_sd = float(summary["sample_sd"]) * scale
            ci_half = float(summary["ci95_half_width"]) * scale
            ypos = y[row]
            color = colors[row]
            panel.plot(
                [mean - sample_sd, mean + sample_sd],
                [ypos, ypos],
                color=color,
                alpha=0.23,
                linewidth=9.0,
                solid_capstyle="round",
                zorder=1,
            )
            panel.errorbar(
                mean,
                ypos,
                xerr=ci_half,
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=2.2,
                capsize=5,
                capthick=1.7,
                markersize=8.0,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=3,
            )
            panel.annotate(
                format(mean, value_format),
                (mean, ypos),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10.5,
                color="#333333",
            )

        panel.set_yticks(y)
        panel.set_yticklabels([short_labels[arm] for arm in arm_order])
        panel.set_title(title, fontweight="bold", pad=10)
        panel.set_xlabel(unit)
        panel.grid(axis="x", color="#D9D9D9", linewidth=0.8)
        panel.grid(axis="y", visible=False)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.tick_params(axis="y", length=0, pad=5)
        panel.margins(x=0.18, y=0.22)

    note = axes[1, 2]
    note.axis("off")
    note.text(0.04, 0.90, "Uncertainty encoding", fontsize=17,
              fontweight="bold", transform=note.transAxes)
    note.plot([0.08, 0.55], [0.69, 0.69], color="#4C78A8", alpha=0.23,
              linewidth=9, solid_capstyle="round", transform=note.transAxes)
    note.text(0.61, 0.69, "sample SD", va="center", fontsize=14,
              transform=note.transAxes)
    note.errorbar(0.31, 0.50, xerr=0.20, fmt="o", color="#4C78A8",
                  ecolor="#4C78A8", elinewidth=2.2, capsize=5,
                  markersize=8, transform=note.transAxes)
    note.text(0.61, 0.50, "95% CI", va="center", fontsize=14,
              transform=note.transAxes)
    note.text(
        0.04,
        0.23,
        "One frozen-policy held-out mean\nper independently trained seed\n($n=10$; 144 periods/seed)",
        fontsize=14,
        linespacing=1.35,
        transform=note.transAxes,
    )

    fig.suptitle(style["title"], fontsize=20, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.017,
        "Labels are across-seed means; pale segments are sample SD; capped bars are two-sided 95% t confidence intervals.",
        ha="center",
        fontsize=13,
    )
    fig.subplots_adjust(
        left=0.13, right=0.985, top=0.91, bottom=0.10,
        wspace=0.54, hspace=0.55,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{style['stem']}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(fig)


def draw_supplemental_group(payload: dict, output_dir: Path) -> None:
    """Draw the response-only five-arm intervention with honest broken axes."""
    group_name = "supplemental_mechanisms"
    group = payload["groups"][group_name]
    style = GROUP_STYLE[group_name]
    arm_order = group["order"]
    short_labels = group["short_labels"]
    stats = group["arms"]
    colors = style["colors"]

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10.5,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(15.4, 9.0))
    outer = fig.add_gridspec(2, 3)
    y = np.arange(len(arm_order))[::-1]

    def values_for(metric: str, scale: float):
        result = []
        for row, arm in enumerate(arm_order):
            summary = stats[arm][metric]
            result.append({
                "mean": float(summary["mean"]) * scale,
                "sd": float(summary["sample_sd"]) * scale,
                "ci": float(summary["ci95_half_width"]) * scale,
            })
        return result

    def draw_rows(ax, rows, vals, value_format):
        for row in rows:
            item = vals[row]
            mean, sample_sd, ci_half = item["mean"], item["sd"], item["ci"]
            ypos, color = y[row], colors[row]
            ax.plot(
                [mean - sample_sd, mean + sample_sd], [ypos, ypos],
                color=color, alpha=0.23, linewidth=9.0,
                solid_capstyle="round", zorder=1,
            )
            ax.errorbar(
                mean, ypos, xerr=ci_half, fmt="o", color=color,
                ecolor=color, elinewidth=2.2, capsize=5, capthick=1.7,
                markersize=8.0, markeredgecolor="white",
                markeredgewidth=0.9, zorder=3,
            )
            ax.annotate(
                format(mean, value_format), (mean, ypos), xytext=(0, 9),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=10.2, color="#333333",
            )

    def decorate(ax, show_y: bool):
        ax.set_ylim(-0.75, len(arm_order) - 0.25)
        ax.set_yticks(y)
        if show_y:
            ax.set_yticklabels([short_labels[arm] for arm in arm_order])
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)

    def limits(items, minimum_pad):
        lows = [v["mean"] - max(v["sd"], v["ci"]) for v in items]
        highs = [v["mean"] + max(v["sd"], v["ci"]) for v in items]
        lo, hi = min(lows), max(highs)
        pad = max((hi - lo) * 0.20, abs((hi + lo) / 2.0) * 0.012, minimum_pad)
        return lo - pad, hi + pad

    split_metrics = {"latency", "d1", "tardiness", "reward"}
    for index, (metric, title, unit, scale, value_format) in enumerate(METRICS):
        row, col = divmod(index, 3)
        vals = values_for(metric, scale)
        if metric not in split_metrics:
            ax = fig.add_subplot(outer[row, col])
            draw_rows(ax, range(len(arm_order)), vals, value_format)
            decorate(ax, True)
            ax.set_title(title, fontweight="bold", pad=10)
            ax.set_xlabel(unit)
            ax.set_xlim(*limits(vals, 0.02))
            continue

        core, outlier = vals[:-1], vals[-1]
        core_lim = limits(core, 0.02)
        out_lim = limits([outlier], 0.02)
        outlier_on_right = outlier["mean"] > max(v["mean"] for v in core)
        widths = [3.15, 1.10] if outlier_on_right else [1.10, 3.15]
        sub = outer[row, col].subgridspec(1, 2, width_ratios=widths, wspace=0.08)
        left = fig.add_subplot(sub[0, 0])
        right = fig.add_subplot(sub[0, 1], sharey=left)
        if outlier_on_right:
            core_ax, out_ax = left, right
        else:
            out_ax, core_ax = left, right
        core_ax.set_xlim(*core_lim)
        out_ax.set_xlim(*out_lim)

        draw_rows(core_ax, range(len(arm_order) - 1), vals, value_format)
        draw_rows(out_ax, [len(arm_order) - 1], vals, value_format)
        decorate(left, True)
        decorate(right, False)
        left.spines["right"].set_visible(False)
        right.spines["left"].set_visible(False)
        core_ax.set_title(title, fontweight="bold", pad=10)
        core_ax.set_xlabel(unit)

        d = 0.018
        mark = dict(color="#666666", clip_on=False, linewidth=1.0)
        left.plot((1 - d, 1 + d), (-d, +d), transform=left.transAxes, **mark)
        left.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=left.transAxes, **mark)
        right.plot((-d, +d), (-d, +d), transform=right.transAxes, **mark)
        right.plot((-d, +d), (1 - d, 1 + d), transform=right.transAxes, **mark)

    note = fig.add_subplot(outer[1, 2])
    note.axis("off")
    note.text(0.04, 0.90, "Uncertainty encoding", fontsize=17,
              fontweight="bold", transform=note.transAxes)
    note.plot([0.08, 0.55], [0.69, 0.69], color="#4C78A8", alpha=0.23,
              linewidth=9, solid_capstyle="round", transform=note.transAxes)
    note.text(0.61, 0.69, "sample SD", va="center", fontsize=14,
              transform=note.transAxes)
    note.errorbar(0.31, 0.50, xerr=0.20, fmt="o", color="#4C78A8",
                  ecolor="#4C78A8", elinewidth=2.2, capsize=5,
                  markersize=8, transform=note.transAxes)
    note.text(0.61, 0.50, "95% CI", va="center", fontsize=14,
              transform=note.transAxes)
    note.text(
        0.04, 0.36,
        "One frozen-policy held-out mean per\n"
        "independently trained seed ($n=10$;\n"
        "144 periods/seed).\n\n"
        "Broken x axes isolate fallback-off;\n"
        "no values or intervals are omitted.",
        fontsize=12.5, linespacing=1.20, va="top", transform=note.transAxes,
    )

    fig.suptitle(style["title"], fontsize=20, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.017,
        "Labels are across-seed means; pale segments are sample SD; capped bars are two-sided 95% t confidence intervals.",
        ha="center", fontsize=13,
    )
    fig.subplots_adjust(
        left=0.15, right=0.985, top=0.91, bottom=0.10,
        wspace=0.52, hspace=0.55,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{style['stem']}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    groups = list(GROUP_STYLE) if args.group == "all" else [args.group]
    for group_name in groups:
        if group_name == "supplemental_mechanisms":
            draw_supplemental_group(payload, args.output_dir)
        else:
            draw_group(payload, group_name, args.output_dir)
        print(f"Wrote {group_name} reply-only figure to {args.output_dir}")


if __name__ == "__main__":
    main()