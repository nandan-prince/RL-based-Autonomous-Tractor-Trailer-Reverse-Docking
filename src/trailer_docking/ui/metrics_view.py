"""Live diagnostics for completed PPO training episodes."""

from __future__ import annotations

import tkinter as tk
from collections import Counter
from dataclasses import replace
from math import radians
from statistics import median
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from typing import Any, cast

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from trailer_docking.core.config import DockingTaskConfiguration
from trailer_docking.environments.rewards import (
    dock_position_cost,
    gaussian_tracking_reward,
    lateral_deviation_cost,
)


class TrainingMetricsView:
    """Plot approach and tracking errors and show outcomes and reward totals."""

    def __init__(self, parent: tk.Widget, *, show_reward_curves: bool = True) -> None:
        self._last_episode: Any = None
        self._reward_configuration: tuple[DockingTaskConfiguration, float] | None = None
        pages = ttk.Notebook(parent)
        self._pages = pages
        pages.pack(fill=tk.BOTH, expand=True)
        history = ttk.Frame(pages)
        rewards = ttk.Frame(pages)
        pages.add(history, text="Episode history")
        self._learning_page = ttk.Frame(pages)
        pages.add(self._learning_page, text="Learning curves")
        if show_reward_curves:
            pages.add(rewards, text="Reward curves")
        else:
            pages.select(self._learning_page)
        self._figure = Figure(figsize=(6, 4), layout="constrained")
        self._dock, self._path = self._figure.subplots(2, 1, sharex=True)
        self._canvas = cast(
            Any,
            FigureCanvasTkAgg(self._figure, master=history),  # type: ignore[no-untyped-call]
        )
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._summary = ScrolledText(
            history, height=7, wrap=tk.WORD, font="TkDefaultFont", state=tk.DISABLED
        )
        self._summary.pack(fill=tk.X)
        self._set_summary("Start PPO training to see completed-episode metrics.")
        reward_figure = Figure(figsize=(6, 4), layout="constrained")
        self._lateral_curve, self._dock_curve = reward_figure.subplots(2, 1)
        self._reward_canvas = cast(
            Any,
            FigureCanvasTkAgg(reward_figure, master=rewards),  # type: ignore[no-untyped-call]
        )
        self._reward_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._reward_label = ttk.Label(rewards, wraplength=500, padding=6)
        self._reward_label.pack(anchor=tk.W)
        self._learning_x_axis = tk.StringVar(value="Simulation steps")
        self._learning_revision: tuple[Any, str] | None = None
        learning_controls = ttk.Frame(self._learning_page, padding=6)
        learning_controls.pack(fill=tk.X)
        ttk.Label(
            learning_controls, text="Trailing 50 episodes · current training run"
        ).pack(side=tk.LEFT)
        for axis in ("Simulation steps", "Training episodes"):
            ttk.Radiobutton(
                learning_controls, text=axis, value=axis, variable=self._learning_x_axis
            ).pack(side=tk.RIGHT, padx=4)
        learning_figure = Figure(figsize=(6, 4), layout="constrained")
        self._learning_axes = learning_figure.subplots(2, 2, sharex=True)
        self._learning_canvas = cast(
            Any,
            FigureCanvasTkAgg(learning_figure, master=self._learning_page),  # type: ignore[no-untyped-call]
        )
        self._learning_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_reward_configuration(
        self, settings: DockingTaskConfiguration, dock_width: float
    ) -> None:
        if self._reward_configuration == (settings, dock_width):
            return
        self._reward_configuration = (settings, dock_width)
        for axis in (self._lateral_curve, self._dock_curve):
            axis.clear()
            axis.grid(alpha=0.25)
        if settings.gaussian_tracking_weights:
            self._plot_gaussian(
                settings.gaussian_tracking_weights,
                score_only=settings.gaussian_alignment_penalty is not None,
            )
        else:
            self._plot_position_costs(settings, dock_width)
        explanation = "Curves show individual per-step terms."
        if settings.gaussian_alignment_penalty is not None:
            explanation = (
                "G scales positive path progress. "
                f"Misalignment costs {settings.gaussian_alignment_penalty:g}"
                " times (1 - G)."
            )
        self._reward_label.configure(
            text=(
                f"{settings.specification_id}. {explanation} "
                f"A successful dock adds {settings.reward_success:+g} once."
            )
        )
        self._reward_canvas.draw_idle()

    def _plot_gaussian(self, weights: tuple[float, ...], *, score_only: bool) -> None:
        lateral_errors = [index * 0.02 for index in range(-100, 101)]
        heading_errors = list(range(-90, 91))
        self._lateral_curve.plot(
            lateral_errors,
            [gaussian_tracking_reward(weights, 0.0, 0.0, e) for e in lateral_errors],
        )
        label = "Alignment score G" if score_only else "Gaussian reward / step"
        self._lateral_curve.set(
            xlabel="Signed tail deviation (m), both headings aligned",
            ylabel=label,
        )
        self._dock_curve.plot(
            heading_errors,
            [
                gaussian_tracking_reward(weights, 0.0, radians(e), 0.0)
                for e in heading_errors
            ],
            label="Trailer heading",
        )
        self._dock_curve.plot(
            heading_errors,
            [
                gaussian_tracking_reward(weights, radians(e), radians(e), 0.0)
                for e in heading_errors
            ],
            linestyle="--",
            label="Both headings",
        )
        self._dock_curve.set(
            xlabel="Heading error (degrees), tail on the line",
            ylabel=label,
        )
        self._dock_curve.legend()

    def _plot_position_costs(
        self, settings: DockingTaskConfiguration, dock_width: float
    ) -> None:
        lateral_errors = [index * 0.02 for index in range(-100, 101)]
        dock_distances = [index * 0.1 for index in range(151)]
        lateral = self._lateral_curve
        dock = self._dock_curve
        lateral.plot(
            lateral_errors,
            [
                -lateral_deviation_cost(settings, error, dock_width)
                for error in lateral_errors
            ],
            label="Configured lateral reward",
        )
        if settings.lateral_quadratic_until_m is not None:
            original = replace(settings, lateral_quadratic_until_m=None)
            lateral.plot(
                lateral_errors,
                [
                    -lateral_deviation_cost(original, error, dock_width)
                    for error in lateral_errors
                ],
                linestyle="--",
                label="Without the convex penalty",
            )
            lateral.legend(loc="lower center")
        lateral.set(xlabel="Signed tail deviation (m)", ylabel="Lateral reward / step")
        dock.plot(
            dock_distances, [-dock_position_cost(settings, d) for d in dock_distances]
        )
        dock.set(
            xlabel="Tail distance to dock target (m)",
            ylabel="Dock position reward / step",
        )

    def _set_summary(self, text: str) -> None:
        scroll_top = self._summary.yview()[0]
        self._summary.configure(state=tk.NORMAL)
        self._summary.delete("1.0", tk.END)
        self._summary.insert("1.0", text)
        self._summary.configure(state=tk.DISABLED)
        self._summary.yview_moveto(scroll_top)

    def refresh(self, history: tuple[Any, ...]) -> None:
        if self._pages.select() == str(self._learning_page):
            self._refresh_learning_curves(history)
        last_episode = history[-1] if history else None
        if last_episode is self._last_episode:
            return
        self._last_episode = last_episode
        recent = history[-100:]
        indices = range(len(history) - len(recent) + 1, len(history) + 1)
        diagnostics = [getattr(record, "diagnostics", None) for record in recent]
        for axis, label, series in (
            (
                self._dock,
                "Distance to dock (m)",
                (
                    ("Final", "final_dock_distance_m"),
                    ("Closest", "closest_dock_distance_m"),
                    ("Closest aligned", "closest_aligned_dock_distance_m"),
                ),
            ),
            (
                self._path,
                "Mean lateral error (m)",
                (
                    ("Whole route", "path_mae_m"),
                    ("Arc", "arc_mae_m"),
                    ("Straight", "straight_mae_m"),
                ),
            ),
        ):
            axis.clear()
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
            for name, attribute in series:
                values = [getattr(item, attribute, None) for item in diagnostics]
                if any(value is not None for value in values):
                    axis.plot(indices, values, label=name, marker=".", markersize=3)
            if axis.lines:
                axis.legend(loc="upper right", fontsize="small")
        self._path.set_xlabel("Completed training episode")
        self._canvas.draw_idle()

        recent = history[-50:]
        if not recent:
            self._set_summary("Waiting for the first completed training episode.")
            return
        outcomes = Counter(record.outcome for record in recent)
        counts = ", ".join(
            f"{key.replace('_', ' ')} {n}" for key, n in outcomes.items()
        )
        measured = [
            record.diagnostics
            for record in recent
            if getattr(record, "diagnostics", None) is not None
        ]
        text = f"Last {len(recent)} training episodes\nOutcomes  {counts}"
        if measured:
            full_rig = [
                item.full_rig_success
                for item in measured
                if getattr(item, "full_rig_success", None) is not None
            ]
            if full_rig:
                text += f"\nFull-rig parks  {sum(full_rig)}/{len(full_rig)}"
            final_distance = median(item.final_dock_distance_m for item in measured)
            aligned = sum(
                item.closest_aligned_dock_distance_m is not None
                and item.closest_aligned_dock_distance_m <= 1
                for item in measured
            )
            drifted = sum(item.drifted for item in measured)
            recovered = sum(item.recovered for item in measured)
            straight = sum(item.straight_steps > 0 for item in measured)
            positive = Counter[str]()
            negative = Counter[str]()
            for item in measured:
                positive.update(item.positive_reward_terms)
                negative.update(item.negative_reward_terms)
            amounts = ", ".join(
                f"{key.replace('_', ' ')} "
                f"{positive[key] / len(measured):+.2f} / "
                f"{negative[key] / len(measured):.2f}"
                for key in sorted(positive.keys() | negative.keys())
            )
            text += (
                f"\nMedian final distance  {final_distance:.2f} m"
                f"   Aligned within 1 m  {aligned}/{len(measured)}"
                f"\nReached arc  {sum(item.arc_steps > 0 for item in measured)}"
                f"   Reached straight  {straight}"
                f"   Recovered after drift  {recovered}/{drifted}"
                f"\nMean reward terms per episode (earned / lost)  {amounts}"
            )
        self._set_summary(text)

    def _refresh_learning_curves(self, history: tuple[Any, ...]) -> None:
        last = history[-1] if history else None
        x_label = self._learning_x_axis.get()
        if self._learning_revision == (last, x_label):
            return
        self._learning_revision = (last, x_label)
        current = history[-(last.index + 1) :] if last is not None else ()
        x = (
            [item.timesteps for item in current]
            if x_label == "Simulation steps"
            else range(1, len(current) + 1)
        )
        heading = [getattr(item, "diagnostics", None) for item in current]
        full_rig = [getattr(item, "full_rig_success", None) for item in heading]
        success_series: list[tuple[str, list[float | None]]] = [
            ("Trailer dock", [100.0 * item.success for item in current]),
        ]
        if any(value is not None for value in full_rig):
            success_series.append(
                (
                    "Full rig",
                    [
                        100.0 * value if value is not None else None
                        for value in full_rig
                    ],
                )
            )
        for axis, label, series in (
            (
                self._learning_axes[0, 0],
                "Mean episode return",
                (("Return", [item.total_reward for item in current]),),
            ),
            (
                self._learning_axes[0, 1],
                "Mean episode length (steps)",
                (("Length", [item.steps for item in current]),),
            ),
            (
                self._learning_axes[1, 0],
                "Docking success (%)",
                success_series,
            ),
            (
                self._learning_axes[1, 1],
                "Mean absolute heading error (deg)",
                (
                    (
                        "Tractor",
                        [
                            getattr(item, "tractor_heading_mae_deg", None)
                            for item in heading
                        ],
                    ),
                    (
                        "Trailer",
                        [
                            getattr(item, "trailer_heading_mae_deg", None)
                            for item in heading
                        ],
                    ),
                ),
            ),
        ):
            axis.clear()
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
            for name, values in series:
                axis.plot(x, _rolling_episode_mean(values), label=name)
            if len(series) > 1:
                axis.legend()
        self._learning_axes[1, 0].set_ylim(-2, 102)
        for axis in self._learning_axes[1]:
            axis.set_xlabel(x_label)
        self._learning_canvas.draw_idle()


def _rolling_episode_mean(values: list[Any]) -> np.ndarray:
    """Average the preceding 50 completed episodes, skipping missing values."""

    numeric = np.asarray(values, dtype=float)
    valid = np.isfinite(numeric)
    cumulative = np.r_[0.0, np.cumsum(np.where(valid, numeric, 0.0))]
    counts = np.r_[0, np.cumsum(valid)]
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - 50)
    windows = counts[end] - counts[start]
    return np.divide(
        cumulative[end] - cumulative[start],
        windows,
        out=np.full(len(values), np.nan),
        where=windows > 0,
    )
