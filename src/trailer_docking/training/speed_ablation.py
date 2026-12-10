"""Train compact speed-control PPO policies and export presentation curves."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass, replace
from importlib.metadata import version
from math import exp, hypot, isclose
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from trailer_docking.core.state import VehicleCommand, VehicleState
from trailer_docking.environments.docking_env import ActionArray, TrailerDockingEnv
from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_episodes
from trailer_docking.evaluation.scenarios import BuiltScenario, Scenario
from trailer_docking.training.config import TrainingConfig
from trailer_docking.training.environment import Observation, ScenarioDockingEnv
from trailer_docking.training.session import (
    _git_revision,
    file_sha256,
    runtime_summary,
)

DEFAULT = Path("configs/training/ppo_compact_speed_ablation_v1.yaml")
SINGLE_CONFIG = Path("configs/training/ppo_compact_signed_speed_mixed_v1.yaml")
REVERSE_CONFIG = Path("configs/training/ppo_compact_variable_reverse_mixed_v1.yaml")
ARMS = ("fixed_reverse", "signed_speed")
LABELS = {
    "fixed_reverse": "Fixed reverse",
    "signed_speed": "Signed speed",
    "variable_reverse": "Variable reverse",
}
COLORS = {
    "fixed_reverse": "#476070",
    "signed_speed": "#087C6B",
    "variable_reverse": "#087C6B",
    "straight": "#087C6B",
    "arc30": "#3858A3",
}
ROUTE_LABELS = {"straight": "Straight", "arc30": "30° arc (both sides)"}
SPEED_EPS = 1e-5


@dataclass(frozen=True)
class AlignmentReward:
    gaussian_tracking_weights: tuple[float, float, float]
    gaussian_alignment_penalty: float
    dock_proximity: float
    dock_proximity_radius_m: float

    def __post_init__(self) -> None:
        if len(self.gaussian_tracking_weights) != 3:
            raise ValueError("the Gaussian alignment score needs three weights")
        if (
            not all(
                np.isfinite(value) and value >= 0
                for value in (
                    *self.gaussian_tracking_weights,
                    self.gaussian_alignment_penalty,
                    self.dock_proximity,
                )
            )
            or not np.isfinite(self.dock_proximity_radius_m)
            or self.dock_proximity_radius_m <= 0
        ):
            raise ValueError(
                "reward weights need finite nonnegative values and positive radius"
            )


class AlignmentDockingTask(TrailerDockingEnv):
    """Historical 30-degree Gaussian/proximity reward, isolated to this study."""

    def __init__(
        self, shaping: AlignmentReward, *, reverse_only: bool = False, **kwargs: Any
    ) -> None:
        self.shaping = shaping
        self.reverse_only = reverse_only
        super().__init__(**kwargs)

    def _command(self, action: ActionArray) -> VehicleCommand:
        if self.reverse_only:
            # Use the entire normalized action range for reverse and stop.
            action = action.copy()
            action[1] = (action[1] - 1.0) / 2.0
        return super()._command(action)

    def _potential(self) -> float:
        errors = self.status.errors
        distance = hypot(errors.longitudinal, errors.lateral)
        return self.shaping.dock_proximity * max(
            0.0, 1.0 - distance / self.shaping.dock_proximity_radius_m
        )

    def reset(self, **kwargs: Any) -> Any:
        result = super().reset(**kwargs)
        self._previous_proximity = self._potential()
        return result

    def _reward(self, state: VehicleState) -> float:
        # Reuse the task's outcome definitions and terminal terms.
        super()._reward(state)
        errors = (
            self.tracking.tractor_heading_error,
            self.tracking.trailer_heading_error,
            self.tracking.lateral_error,
        )
        alignment = exp(
            -sum(
                weight * error**2
                for weight, error in zip(
                    self.shaping.gaussian_tracking_weights, errors, strict=True
                )
            )
        )
        progress = self.settings.reward_progress * (
            self._previous_distance - self.tracking.distance_to_goal
        )
        failed = not self.status.success and (
            self.status.terminated or self._steps >= self.settings.max_episode_steps
        )
        potential = 0.0 if failed else self._potential()
        self._reward_terms = {
            "progress": min(progress, 0.0) + max(progress, 0.0) * alignment,
            "misalignment": -self.shaping.gaussian_alignment_penalty
            * (1.0 - alignment),
            "dock_proximity": potential - self._previous_proximity,
            **{
                key: self._reward_terms[key]
                for key in ("success", "collision", "jackknife", "out_of_bounds")
            },
        }
        self._previous_proximity = potential
        return sum(self._reward_terms.values())


class SpeedAblationEnv(ScenarioDockingEnv):
    """Keep the base observation vector and reuse the plant's speed mapping."""

    def __init__(
        self,
        scenario: Scenario,
        arm: str,
        shaping: AlignmentReward,
        steps: int,
    ) -> None:
        if arm not in LABELS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.shaping = shaping
        super().__init__(scenario, backend="2d", max_episode_steps=steps)

    def _make_task_env(self, built: BuiltScenario) -> AlignmentDockingTask:
        steps = self.max_episode_steps
        assert steps is not None
        return AlignmentDockingTask(
            self.shaping,
            reverse_only=self.arm == "variable_reverse",
            vehicle=built.vehicle,
            dock=built.dock,
            task_settings=replace(built.task, max_episode_steps=steps),
            action_mode="fixed_reverse" if self.arm == "fixed_reverse" else "teleop",
            backend="2d",
            planner=self.scenario.planner,
            obstacles=built.obstacles,
            scale_goal_by_workspace=self.scenario.observation_mode != "legacy",
        )

    def reset(self, **kwargs: Any) -> Any:
        observation, info = super().reset(**kwargs)
        self._return = self._lateral = self._heading = self._peak_hitch = 0.0
        self._forward_m = 0.0
        self._forward_segments = self._previous_sign = 0
        return observation, info

    def step(self, action: Any) -> Any:
        obs, reward, terminal, timeout, info = super().step(action)
        dt = self.built.vehicle.timing.controller_period
        speed = self.state.longitudinal_speed
        tracking = self.task_env.tracking
        self._return += reward
        self._lateral += abs(tracking.lateral_error)
        self._heading += abs(tracking.trailer_heading_error)
        self._peak_hitch = max(self._peak_hitch, abs(self.state.articulation_angle))
        if speed > SPEED_EPS:
            self._forward_m += speed * dt
            self._forward_segments += self._previous_sign != 1
            self._previous_sign = 1
        elif speed < -SPEED_EPS:
            self._previous_sign = -1
        if terminal or timeout:
            info["study_metrics"] = {
                "outcome": info["termination_reason"],
                "success": int(info["is_success"]),
                "total_reward": self._return,
                "steps": self._steps,
                "maneuver_time_s": self._steps * dt,
                "mean_cross_track_error_m": self._lateral / self._steps,
                "mean_trailer_heading_error_deg": np.degrees(
                    self._heading / self._steps
                ),
                "peak_articulation_deg": np.degrees(self._peak_hitch),
                "final_lateral_error_m": info["docking_error_lateral"],
                "final_longitudinal_error_m": info["docking_error_longitudinal"],
                "forward_distance_m": self._forward_m,
                "forward_segments": self._forward_segments,
            }
        return obs, reward, terminal, timeout, info


class MixedRouteEnv(gym.Env[Observation, Observation]):
    """Alternate route families by episode while training one speed policy."""

    def __init__(
        self,
        routes: dict[str, Scenario],
        shaping: AlignmentReward,
        steps: int,
        arm: str = "signed_speed",
    ) -> None:
        super().__init__()
        self.routes = {
            route: SpeedAblationEnv(routes[route], arm, shaping, steps)
            for route in ROUTE_LABELS
        }
        self._index = 0
        self._active = "straight"
        straight = self.routes["straight"]
        arc30 = self.routes["arc30"]
        self.action_space = straight.action_space
        self.observation_space = straight.observation_space
        if (
            arc30.action_space != self.action_space
            or arc30.observation_space != self.observation_space
        ):
            self.close()
            raise ValueError(
                "both training routes must share the same action and observation spaces"
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> Any:
        if options:
            raise ValueError(
                "mixed training chooses its own route; evaluate each route separately"
            )
        super().reset(seed=seed)
        if seed is not None:
            self._index = 0
        self._active = ("straight", "arc30")[self._index % 2]
        self._index += 1
        # The checked-in held-out seed ranges are below this training-only range.
        start_seed = int(self.np_random.integers(1_000_000, 2**31))
        obs, info = self.routes[self._active].reset(seed=start_seed)
        return obs, {**info, "training_route": self._active}

    def step(self, action: Any) -> Any:
        obs, reward, terminal, timeout, info = self.routes[self._active].step(action)
        if terminal or timeout:
            info["study_metrics"]["training_route"] = self._active
        return obs, reward, terminal, timeout, info

    def close(self) -> None:
        for env in self.routes.values():
            env.close()


def training_curves(
    label: str,
    arm: str,
    rows: list[dict[str, Any]],
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    if not rows or "training_route" not in rows[0]:
        return [(label, arm, rows)]
    return [
        (label, key, [row for row in rows if row["training_route"] == key])
        for key, label in ROUTE_LABELS.items()
    ]


def write_yaml(path: Path, content: Any) -> None:
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_curves(
    series: list[tuple[str, str, list[dict[str, Any]]]],
    directory: Path,
    name: str,
    window: int,
    *,
    live: bool = False,
) -> None:
    # Headless on the training host; view the browser dashboard or the PNG.
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fields = (
        ("total_reward", "Episode return", 1),
        ("success", "Docking success (%)", 100),
        ("mean_cross_track_error_m", "Cross-track MAE (m)", 1),
        ("mean_trailer_heading_error_deg", "Trailer heading MAE (°)", 1),
        ("peak_articulation_deg", "Mean peak articulation (°)", 1),
        ("forward_distance_m", "Forward distance per episode (m)", 1),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.0), layout="constrained")
    for ax, (key, title, scale) in zip(axes.flat, fields, strict=True):
        for label, arm, rows in series:
            if not rows:
                continue
            vals = np.asarray([float(row[key]) * scale for row in rows])
            summed = np.r_[0.0, np.cumsum(vals)]
            indices = np.arange(1, len(vals) + 1)
            starts = np.maximum(indices - window, 0)
            ax.plot(
                [row["training_steps"] / 1e6 for row in rows],
                (summed[indices] - summed[starts]) / (indices - starts),
                label=label,
                color=COLORS[arm],
                alpha=0.65,
            )
        ax.set(title=title, xlabel="Training steps (millions)")
        ax.grid(alpha=0.2)
        if key == "success":
            ax.set_ylim(-3, 103)
    for axis in axes.flat:
        if axis.lines:
            axis.legend(fontsize=7)
            break
    fig.suptitle(f"{name.replace('_', ' ')} · trailing up to {window} episodes")
    if live:
        temp = directory / f".{name}.tmp.png"
        fig.savefig(temp, dpi=115)
        temp.replace(directory / f"{name}.png")
    else:
        for suffix in ("png", "svg"):
            fig.savefig(directory / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def live_page(directory: Path, condition: str, refresh: int) -> None:
    (directory / "live.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="{refresh}">'
        "<title>Compact PPO speed ablation</title>"
        '<body style="font-family:system-ui;margin:2rem">'
        f"<h1>{condition}</h1><p>Updates after completed episodes. "
        "Terminal output reports the current step count.</p>"
        '<img src="live.png" alt="Live training curves" style="max-width:100%">'
        "</body></html>\n",
        encoding="utf-8",
    )


class LearningLogger(BaseCallback):
    def __init__(
        self,
        csv_path: Path,
        checkpoint_dir: Path,
        figures: Path,
        condition: str,
        arm: str,
        config: TrainingConfig,
        window: int,
        refresh: int,
    ) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []
        self.csv_path = csv_path
        self.checkpoint_dir = checkpoint_dir
        self.figures = figures
        self.condition, self.arm = condition, arm
        self.config, self.window, self.refresh = config, window, refresh
        self.last_plot = self.last_report = time.monotonic()
        self.last_checkpoint = 0
        self.checkpoint_dir.mkdir()
        self.file = csv_path.open("x", newline="", encoding="utf-8")
        self.writer: csv.DictWriter[str] | None = None

    def _on_step(self) -> bool:
        now = time.monotonic()
        if self.locals["dones"][0]:
            row = {
                "training_steps": self.num_timesteps,
                **self.locals["infos"][0]["study_metrics"],
            }
            if self.writer is None:
                self.writer = csv.DictWriter(self.file, fieldnames=list(row))
                self.writer.writeheader()
            self.writer.writerow(row)
            self.file.flush()
            self.rows.append(row)
            if len(self.rows) == 1 or now - self.last_plot >= self.refresh:
                save_curves(
                    training_curves(self.condition, self.arm, self.rows),
                    self.figures,
                    "live",
                    self.window,
                    live=True,
                )
                self.last_plot = now
        if self.num_timesteps - self.last_checkpoint >= self.config.checkpoint_interval:
            self.model.save(self.checkpoint_dir / f"policy_{self.num_timesteps}.zip")
            self.last_checkpoint = self.num_timesteps
        if now - self.last_report >= self.refresh:
            print(
                f"{self.condition}: {self.num_timesteps:,}/"
                f"{self.config.total_timesteps:,} steps, {len(self.rows)} episodes",
                flush=True,
            )
            self.last_report = now
        return True


def evaluate(
    model: PPO,
    env: SpeedAblationEnv,
    episodes: tuple[ResolvedEpisode, ...],
) -> list[dict[str, Any]]:
    rows = []
    for episode in episodes:
        obs, _ = env.reset(options={"resolved_episode": episode})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        rows.append(
            {
                "episode_seed": episode.seed,
                "episode_fingerprint": info["episode_fingerprint"],
                "start_side": (
                    ("original" if episode.trailer_yaw >= 0 else "mirrored")
                    if env.scenario.planner == "arc_30"
                    else "centerline"
                ),
                **info["study_metrics"],
            }
        )
    return rows


def summarize(
    rows: list[dict[str, Any]],
    *,
    selected_arms: tuple[str, ...] = ARMS,
) -> dict[str, Any]:
    """Report seed-level and paired counts, rather than pooling pseudo-replicates."""
    output: dict[str, Any] = {}
    for route in sorted({row["route"] for row in rows}):
        route_rows = [row for row in rows if row["route"] == route]
        arms = {}
        for arm in selected_arms:
            groups = {}
            for seed in sorted({row["training_seed"] for row in route_rows}):
                trials = [
                    row
                    for row in route_rows
                    if row["arm"] == arm and row["training_seed"] == seed
                ]
                successes = [trial for trial in trials if trial["success"]]
                groups[seed] = {
                    "episodes": len(trials),
                    "docks": len(successes),
                    "success_rate": len(successes) / len(trials),
                    "outcomes": {
                        reason: sum(trial["outcome"] == reason for trial in trials)
                        for reason in sorted({trial["outcome"] for trial in trials})
                    },
                    "mean_success_time_s": (
                        mean(row["maneuver_time_s"] for row in successes)
                        if successes
                        else None
                    ),
                    "trials_with_forward_motion": sum(
                        trial["forward_distance_m"] > 0 for trial in trials
                    ),
                }
            rates = [group["success_rate"] for group in groups.values()]
            arms[arm] = {
                "seeds": groups,
                "mean_seed_success_rate": mean(rates),
                "sample_sd_seed_success_rate": stdev(rates) if len(rates) > 1 else None,
            }
        output[route] = {"arms": arms}
        if selected_arms != ARMS:
            continue
        fixed = {
            (r["training_seed"], r["episode_fingerprint"]): r["success"]
            for r in route_rows
            if r["arm"] == ARMS[0]
        }
        signed = {
            (r["training_seed"], r["episode_fingerprint"]): r["success"]
            for r in route_rows
            if r["arm"] == ARMS[1]
        }
        if fixed.keys() != signed.keys():
            raise ValueError("evaluation cases are not paired")
        output[route]["discordant_by_training_seed"] = {
            seed: {
                "fixed_only": sum(
                    fixed[key] > signed[key] for key in fixed if key[0] == seed
                ),
                "signed_only": sum(
                    signed[key] > fixed[key] for key in fixed if key[0] == seed
                ),
            }
            for seed in sorted({key[0] for key in fixed})
        }
    return output


def prepare(path: Path) -> tuple[Any, ...]:
    study = yaml.safe_load(path.read_text(encoding="utf-8"))
    protocol = study.get("training_protocol", "ablation")
    if protocol not in ("ablation", "mixed"):
        raise ValueError("unknown training protocol")
    valid_arms = (
        (["signed_speed"], ["variable_reverse"])
        if protocol == "mixed"
        else (list(ARMS),)
    )
    if (
        study["arms"] not in valid_arms
        or study["init"] != "scratch"
        or study["backend"] != "2d"
    ):
        raise ValueError("study requires the protocol's arms, scratch training, and 2D")
    if protocol == "mixed" and (
        len(study["training_seeds"]) != 1
        or any(
            settings["seed"] + settings["episodes"] > 1_000_000
            for settings in study["evaluation"].values()
        )
    ):
        raise ValueError(
            "the mixed protocol needs one seed and held-out seeds below 1M"
        )
    config = TrainingConfig(**study["ppo"], backend="2d", evaluation_episodes=0)
    shaping = AlignmentReward(**study["reward"])
    routes = {name: Scenario.load(source) for name, source in study["routes"].items()}
    if set(routes) != {"straight", "arc30"} or set(study["evaluation"]) != set(routes):
        raise ValueError("both straight and arc30 require explicit evaluation sets")
    if (
        len(set(study["training_seeds"])) != len(study["training_seeds"])
        or not study["training_seeds"]
        or min(study["training_seeds"]) < 0
    ):
        raise ValueError("training seeds must be distinct nonnegative integers")
    frozen_path = study.get("evaluation_resolved_episodes")
    if frozen_path is None:
        episodes = {
            name: resolve_episodes(scenario, **study["evaluation"][name])
            for name, scenario in routes.items()
        }
    else:
        frozen = yaml.safe_load(Path(frozen_path).read_text(encoding="utf-8"))
        if set(frozen) != set(routes):
            raise ValueError("frozen episode file must contain both configured routes")
        episodes = {
            name: tuple(ResolvedEpisode.from_dict(row) for row in rows)
            for name, rows in frozen.items()
        }
        for name, items in episodes.items():
            start = study["evaluation"][name]["seed"]
            count = study["evaluation"][name]["episodes"]
            if [episode.seed for episode in items] != list(range(start, start + count)):
                raise ValueError(f"{name}: frozen seeds differ from the configured set")
            if any(ep.scenario_fingerprint != routes[name].fingerprint for ep in items):
                raise ValueError(f"{name}: frozen cases do not match the scenario")
    return study, config, shaping, routes, episodes


def preflight(
    config: TrainingConfig,
    shaping: AlignmentReward,
    routes: dict[str, Scenario],
    episodes: dict[str, tuple[ResolvedEpisode, ...]],
    arms: tuple[str, ...] = ARMS,
) -> None:
    """Verify frozen resets, full-reverse parity and the configured speed range."""
    variable_arm = "variable_reverse" if "variable_reverse" in arms else "signed_speed"
    for name, scenario in routes.items():
        envs = tuple(
            SpeedAblationEnv(scenario, arm, shaping, config.max_episode_steps)
            for arm in ("fixed_reverse", variable_arm)
        )
        fixed, variable = envs
        try:
            assert fixed.action_space.shape == (1,) and variable.action_space.shape == (
                2,
            )
            assert fixed.observation_space == variable.observation_space
            limits = fixed.built.vehicle.limits
            target = fixed.built.vehicle.command.nominal_target_speed
            assert isclose(target, -limits.reverse_speed_abs_max)
            for episode in episodes[name]:
                resets = [
                    env.reset(options={"resolved_episode": episode}) for env in envs
                ]
                np.testing.assert_array_equal(resets[0][0], resets[1][0])
                assert all(
                    info["episode_fingerprint"] == episode.episode_fingerprint
                    for _, info in resets
                )
                assert all(info["termination_reason"] is None for _, info in resets)
            for rate in (0.0, 0.15, -0.2):
                a = fixed.step(np.asarray([rate], dtype=np.float32))
                b = variable.step(np.asarray([rate, -1.0], dtype=np.float32))
                np.testing.assert_array_equal(a[0], b[0])
                assert a[1:4] == b[1:4]
            if variable_arm == "variable_reverse":
                for action, speed in ((0.0, target / 2.0), (1.0, 0.0)):
                    for _ in range(12):
                        variable.step(np.asarray([0.0, action], dtype=np.float32))
                        assert variable.state.longitudinal_speed <= 0.0
                    assert isclose(
                        variable.state.longitudinal_speed, speed, abs_tol=1e-6
                    )
            else:
                for _ in range(12):
                    variable.step(np.asarray([0.0, 1.0], dtype=np.float32))
                assert variable.state.longitudinal_speed > 0.0
        finally:
            for env in envs:
                env.close()
        print(
            f"{name}: {len(episodes[name])} paired resets; "
            "reward and observation parity OK"
        )


def save_heldout_chart(summary: dict[str, Any], directory: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, len(summary), figsize=(9, 3.75), layout="constrained")
    for axis, (route, results) in zip(axes, summary.items(), strict=True):
        arms = tuple(results["arms"])
        groups = [results["arms"][arm] for arm in arms]
        if len(arms) > 1:
            for seed in sorted(groups[0]["seeds"]):
                rates = [100 * group["seeds"][seed]["success_rate"] for group in groups]
                axis.plot([0, 1], rates, ".-", alpha=0.4, color="#476070", lw=1)
        means = [100 * group["mean_seed_success_rate"] for group in groups]
        for index, (arm, rate) in enumerate(zip(arms, means, strict=True)):
            axis.scatter(index, rate, color=COLORS[arm], marker="D", s=48, zorder=3)
            axis.annotate(
                f"{rate:.1f}%",
                (index, rate),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=COLORS[arm],
            )
        axis.set(
            xlim=(-0.3, len(arms) - 0.55),
            ylim=(-4, 104),
            ylabel="Held-out docking success (%)",
            title=ROUTE_LABELS[route],
        )
        axis.set_xticks(range(len(arms)), [LABELS[arm] for arm in arms])
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "One final speed policy · 100 held-out starts per route"
        if len(next(iter(summary.values()))["arms"]) == 1
        else "Final checkpoints · lines pair training seeds · diamonds are seed means"
    )
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"heldout_success.{suffix}", dpi=180)
    plt.close(fig)


def run_study(path: Path, experiment_id: str) -> None:
    study, config, shaping, routes, episodes = prepare(path)
    selected_arms = tuple(study["arms"])
    preflight(config, shaping, routes, episodes, selected_arms)
    results = Path("results") / experiment_id
    artifacts = Path("artifacts") / experiment_id
    figures = Path("reports/presentation") / experiment_id
    experiment = Path("configs/experiments") / f"{experiment_id}.yaml"
    for output in (results, artifacts, figures, experiment):
        if output.exists():
            raise FileExistsError(output)
    for directory in (results, artifacts, figures, results / "training"):
        directory.mkdir(parents=True, exist_ok=False)
    write_yaml(
        experiment,
        {
            "experiment_id": experiment_id,
            **study,
            "resolved_scenarios": {
                name: scenario.to_dict() for name, scenario in routes.items()
            },
        },
    )
    write_yaml(
        results / "resolved_episodes.yaml",
        {name: [ep.to_dict() for ep in items] for name, items in episodes.items()},
    )
    files = {path, Path(__file__), *map(Path, study["routes"].values())}
    if "evaluation_resolved_episodes" in study:
        files.add(Path(study["evaluation_resolved_episodes"]))
    for scenario in routes.values():
        files.update((scenario.vehicle_path, scenario.dock_path, scenario.task_path))
    manifest: dict[str, Any] = {
        "experiment_id": experiment_id,
        "status": "running",
        "config": str(experiment),
        "git": _git_revision(),
        "runtime": runtime_summary(),
        "dependencies": {
            pkg: version(pkg)
            for pkg in (
                "gymnasium",
                "stable-baselines3",
                "torch",
                "numpy",
                "matplotlib",
            )
        },
        "inputs": {str(file): file_sha256(file) for file in sorted(files)},
        "resolved_episodes": "resolved_episodes.yaml",
        "runs": [],
        "presentation_figures": str(figures),
    }
    window = study["monitoring"]["rolling_episodes"]
    refresh = study["monitoring"]["refresh_seconds"]
    if window < 1 or refresh < 1:
        raise ValueError("monitoring window and refresh interval must be positive")
    all_trials: list[dict[str, Any]] = []
    manifest_path = results / "manifest.yaml"
    write_yaml(manifest_path, manifest)
    mixed = study.get("training_protocol") == "mixed"
    jobs = [
        (route, seed, arm)
        for route in (("mixed",) if mixed else routes)
        for seed in study["training_seeds"]
        for arm in selected_arms
    ]
    series_by_route: dict[str, list[tuple[str, str, list[dict[str, Any]]]]] = {}
    try:
        for route, seed, arm in jobs:
            name = f"{route}_{arm}_seed{seed}"
            live_page(figures, name, refresh)
            save_curves([], figures, "live", window, live=True)
            print(f"Training {name}; monitor {figures / 'live.html'}", flush=True)
            checkpoint_dir = artifacts / name
            env = (
                MixedRouteEnv(routes, shaping, config.max_episode_steps, arm=arm)
                if mixed
                else SpeedAblationEnv(
                    routes[route], arm, shaping, config.max_episode_steps
                )
            )
            entry = {
                "route": route,
                "arm": arm,
                "seed": seed,
                "status": "running",
                "training_csv": f"training/{name}.csv",
            }
            manifest["runs"].append(entry)
            write_yaml(manifest_path, manifest)
            try:
                model = PPO(
                    "MlpPolicy",
                    env,
                    seed=seed,
                    device=config.device,
                    learning_rate=config.learning_rate,
                    n_steps=config.n_steps,
                    batch_size=config.batch_size,
                    n_epochs=config.n_epochs,
                    gamma=config.gamma,
                    gae_lambda=config.gae_lambda,
                    clip_range=config.clip_range,
                    normalize_advantage=config.normalize_advantage,
                    ent_coef=config.entropy_coefficient,
                    vf_coef=config.value_coefficient,
                    max_grad_norm=config.max_grad_norm,
                )
                logger = LearningLogger(
                    results / entry["training_csv"],
                    checkpoint_dir,
                    figures,
                    name,
                    arm,
                    config,
                    window,
                    refresh,
                )
                try:
                    model.learn(total_timesteps=config.total_timesteps, callback=logger)
                finally:
                    logger.file.close()
                final = checkpoint_dir / "policy_final.zip"
                model.save(final)
                curves = training_curves(f"{LABELS[arm]} s{seed}", arm, logger.rows)
                save_curves(curves, figures, name, window)
                series_by_route.setdefault(route, []).extend(curves)
                for eval_route in routes if mixed else (route,):
                    evaluation_env = SpeedAblationEnv(
                        routes[eval_route], arm, shaping, config.max_episode_steps
                    )
                    try:
                        all_trials.extend(
                            {
                                "route": eval_route,
                                "arm": arm,
                                "training_seed": seed,
                                **trial,
                            }
                            for trial in evaluate(
                                model, evaluation_env, episodes[eval_route]
                            )
                        )
                    finally:
                        evaluation_env.close()
                write_csv(results / "metrics.csv", all_trials)
                entry.update(
                    status="complete",
                    checkpoint=str(final),
                    checkpoint_sha256=file_sha256(final),
                    actual_timesteps=model.num_timesteps,
                )
                write_yaml(manifest_path, manifest)
            finally:
                env.close()
        for route, series in series_by_route.items():
            save_curves(series, figures, f"{route}_learning_curves", window)
        summary = summarize(all_trials, selected_arms=selected_arms)
        content = json.dumps(summary, indent=2) + "\n"
        (results / "summary.json").write_text(content, encoding="utf-8")
        (figures / "heldout_summary.json").write_text(content, encoding="utf-8")
        seed_rows = [
            {"route": route, "arm": arm, "seed": seed, **metrics}
            for route, values in summary.items()
            for arm, groups in values["arms"].items()
            for seed, metrics in groups["seeds"].items()
        ]
        write_csv(figures / "heldout_by_seed.csv", seed_rows)
        save_heldout_chart(summary, figures)
        curve_links = " · ".join(
            f'<a href="{route}_learning_curves.png">{route} learning curves</a>'
            for route in series_by_route
        )
        (figures / "live.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            "<h1>Training and evaluation complete</h1>"
            f"<p>{curve_links} · "
            '<a href="heldout_success.png">Held-out success chart</a> · '
            '<a href="heldout_by_seed.csv">Held-out results</a></p>',
            encoding="utf-8",
        )
        manifest["status"] = "complete"
        print(f"Completed {experiment_id}; figures and summary: {figures}", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        manifest["error"] = repr(error)
        if manifest["runs"] and manifest["runs"][-1]["status"] == "running":
            manifest["runs"][-1]["status"] = manifest["status"]
        raise
    finally:
        write_yaml(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REVERSE_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify setup; never train")
    mode.add_argument(
        "--experiment-id", help="new immutable ID; starts the configured run"
    )
    args = parser.parse_args()
    if args.check:
        study, config, shaping, routes, episodes = prepare(args.config)
        preflight(config, shaping, routes, episodes, tuple(study["arms"]))
        if study.get("training_protocol") == "mixed":
            arm = study["arms"][0]
            env = MixedRouteEnv(routes, shaping, config.max_episode_steps, arm=arm)
            try:
                observed = [
                    env.reset(seed=seed)[1]["training_route"]
                    for seed in (0, None, None)
                ]
                assert observed == ["straight", "arc30", "straight"]
                print(f"One {LABELS[arm].lower()} policy. Alternating resets passed.")
            finally:
                env.close()
        return
    if not re.fullmatch(r"[0-9]{8}-[0-9]{4}_[a-z0-9][a-z0-9_-]*", args.experiment_id):
        parser.error("--experiment-id must look like YYYYMMDD-HHMM_ppo_compact-speed")
    run_study(args.config, args.experiment_id)


if __name__ == "__main__":
    main()
