"""Plot the archived compact and full-size PPO training with the same smoothing."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = ROOT / "reports/presentation"
WINDOW = 100
RUNS = (
    (
        PRESENTATION / "data/first_30deg_training_episodes.csv",
        "Compact 30° · fixed reverse",
        "Additional training steps (millions)",
    ),
    (
        ROOT / "results/20261204-1235_ppo_yardman8-q-s0-run-1-of-1/metrics.csv",
        "Full-size yard · learned speed",
        "Training steps (millions)",
    ),
)


def main():
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
    for column, (path, title, xlabel) in enumerate(RUNS):
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        steps = np.array([int(row["timesteps"]) for row in rows]) / 1e6
        returns = [float(row["total_reward"]) for row in rows]
        successes = [100 * (row["success"] == "True") for row in rows]
        for index, (values, label, color) in enumerate(
            (
                (returns, "Mean episode return", "#205a48"),
                (successes, "Training docks (%)", "#a83f29"),
            )
        ):
            ax = axes[index, column]
            rolling = np.convolve(values, np.ones(WINDOW) / WINDOW, mode="valid")
            ax.plot(steps[WINDOW - 1 :], rolling, color=color, lw=1.75)
            ax.set_xlim(0, steps[-1] * 1.01)
            ax.set_ylabel(label)
            ax.grid(alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            if index == 0:
                ax.set_title(title, loc="left", fontweight="bold")
            else:
                ax.set_xlabel(xlabel)
                ax.set_ylim(-3, 103)
                tail = round(float(rolling[-1]))
                ax.annotate(
                    f"Last 100: {tail} docks",
                    xy=(steps[-1], rolling[-1]),
                    xytext=(-15, 16 if tail < 80 else -25),
                    textcoords="offset points",
                    ha="right",
                    color=color,
                    fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": color},
                )
    figure.suptitle(
        "Trailing 100 completed training episodes · different tasks and reward scales",
        fontsize=15,
    )
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("png", "svg"):
        figure.savefig(
            PRESENTATION / "figures" / f"ppo_compact_vs_yard_training.{suffix}",
            dpi=200,
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
