"""Regenerate the report's result figure from tracked result packages.

Reads ``results/20261208-1410_comparison_maneuver-feature-ladder/metrics.csv``
and writes ``paper/figures/feature_ladder.pdf`` and ``.png``. Run from the
repository root; needs the ``viz`` extra (matplotlib).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LADDER = Path("results/20261208-1410_comparison_maneuver-feature-ladder/metrics.csv")
OUTPUT = Path("paper/figures")
RUNGS = ("b0", "b0r", "b1", "b2", "b3", "b4")
RUNG_LABELS = ("B0", "B0r", "B1", "B2", "B3", "B4")
CONDITIONS = (
    ("open", "Open yard"),
    ("obst", "Obstacle layouts"),
    ("hard", "Hard layouts"),
)
# Fixed categorical order; checked for color-vision separation. Marker shape
# repeats the identity so the figure also reads in grayscale print.
METHODS = (
    ("ppo", "PPO", "#257de0", "o"),
    ("nmpc", "NMPC", "#f47230", "s"),
    ("lqr", "LQR", "#00b894", "^"),
)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def feature_ladder() -> Path:
    with open(LADDER, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["set"] == "test"]
    cell = {(row["condition"], row["rung"], row["method"]): row for row in rows}
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=True)
    for axis, (condition, title) in zip(axes, CONDITIONS, strict=True):
        for method, label, color, marker in METHODS:
            points = [
                (index, cell[(condition, rung, method)])
                for index, rung in enumerate(RUNGS)
                if (condition, rung, method) in cell
            ]
            xs = [index for index, _ in points]
            ys = [float(row["success_percent"]) for _, row in points]
            low = [
                y - float(row["wilson95_low"])
                for y, (_, row) in zip(ys, points, strict=True)
            ]
            high = [
                float(row["wilson95_high"]) - y
                for y, (_, row) in zip(ys, points, strict=True)
            ]
            axis.errorbar(
                xs,
                ys,
                yerr=[low, high],
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=1.6,
                elinewidth=0.8,
                capsize=0,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=label,
                zorder=3,
            )
        axis.set_title(title, fontsize=8, color=INK)
        axis.set_xticks(range(len(RUNGS)), RUNG_LABELS)
        axis.set_xlim(-0.4, len(RUNGS) - 0.6)
        axis.set_ylim(-4, 104)
        axis.set_yticks(range(0, 101, 25))
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=7, colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Successes of 100 episodes", fontsize=7.5, color=MUTED)
    axes[1].set_xlabel(
        "Rung (each adds one feature; B3 and B4 change PPO training only)",
        fontsize=7.5,
        color=MUTED,
    )
    axes[0].legend(
        loc="center right", fontsize=7, frameon=False, labelcolor=INK, handlelength=1.6
    )
    figure.tight_layout(pad=0.4, w_pad=0.8)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUTPUT / f"feature_ladder.{suffix}", dpi=300)
    plt.close(figure)
    return OUTPUT / "feature_ladder.pdf"


if __name__ == "__main__":
    print(feature_ladder())
