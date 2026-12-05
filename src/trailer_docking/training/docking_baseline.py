"""Run the frozen-reference docking baseline in Gymnasium and MuJoCo."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import yaml

from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_tracking_pair
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.comparison import (
    ComparisonMethod,
    run_controlled_comparison,
)
from trailer_docking.training.evaluate import (
    load_policy,
    resolve_policy_path,
    summarize,
)
from trailer_docking.training.methods import nmpc_controller_factory
from trailer_docking.training.session import (
    _git_revision,
    _mujoco_tuning,
    _package_versions,
    _timestamp,
    file_sha256,
    new_experiment_id,
    runtime_summary,
)

RECOVERY_ERROR_M = 0.10
RECOVERY_HOLD_S = 1.0


def _route(label: str, values: dict[str, Any], task: Path) -> Scenario:
    base = Scenario.load(values["scenario"])
    direction = values["direction"]
    if direction not in (-1, 0, 1):
        raise ValueError(f"{label}: direction must be -1, 0, or 1")
    start = base.start
    if "standoff" in values:
        start = replace(start, standoff=tuple(values["standoff"]))
    return replace(
        base,
        name=label,
        task_path=task,
        start=start,
        observation_mode="path_guided",
        planner="centerline" if direction == 0 else base.planner,
        randomization=replace(base.randomization, mirror_starts=False),
    )


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def _trace_summary(path: Path, offset: bool) -> dict[str, Any]:
    """Score tracking and online timing on all control steps until termination."""
    errors: dict[str, list[float]] = {"arc": [], "straight": []}
    times: list[float] = []
    deadline_misses = 0
    by_episode = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            elapsed = float(row["controller_time_ms"])
            deadline = float(row["controller_period_ms"])
            error = abs(float(row["lateral_error_m"]))
            times.append(elapsed)
            deadline_misses += elapsed > deadline
            errors[row["path_segment"]].append(error)
            if offset:
                by_episode[row["episode"]].append(
                    (float(row["time_s"]), float(row["distance_travelled_m"]), error)
                )

    recovered = []
    for trace in by_episode.values():
        entry = None
        for time_s, distance, error in trace:
            if error > RECOVERY_ERROR_M:
                entry = None
            elif entry is None:
                entry = time_s, distance
            elif time_s - entry[0] >= RECOVERY_HOLD_S - 1e-9:
                recovered.append(entry[1])
                break

    summary = {
        "controller_median_ms": median(times),
        "controller_p95_ms": float(np.percentile(times, 95)),
        "controller_deadline_misses": deadline_misses,
        "controller_deadline_miss_rate": deadline_misses / len(times),
        "sustained_recovery_episodes": len(recovered) if offset else None,
        "median_recovery_distance_m": median(recovered) if recovered else None,
    }
    for segment, values in (
        ("route", errors["arc"] + errors["straight"]),
        *errors.items(),
    ):
        summary[f"{segment}_samples"] = len(values)
        summary[f"{segment}_rmse_m"] = (
            sqrt(mean(value**2 for value in values)) if values else None
        )
        summary[f"{segment}_max_abs_m"] = max(values, default=None)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="also run this PPO checkpoint")
    parser.add_argument(
        "--episodes", type=int, help="override the budget per condition"
    )
    parser.add_argument("--seed", type=int, help="override the first episode seed")
    parser.add_argument(
        "--backends", nargs="+", choices=("2d", "3d"), default=("2d", "3d")
    )
    parser.add_argument("--purpose")
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    matrix_path = config.get("matrix")
    if matrix_path is not None:
        matrix = yaml.safe_load(Path(matrix_path).read_text(encoding="utf-8"))
        config = {**matrix, **config}
    count = config["episodes_per_condition"] if args.episodes is None else args.episodes
    seed = config["seed"] if args.seed is None else args.seed
    limit = config["max_episode_steps"]
    offset = config["lateral_offset_m"]
    if count < 1 or seed < 0 or limit < 1 or not isfinite(offset) or offset <= 0:
        parser.error(
            "episodes, step limit, and offset must be positive; seed cannot be negative"
        )
    backends = tuple(dict.fromkeys(args.backends))
    controllers = ControllerConfigurations.load(config["controller_config"])
    policy_source = args.policy if args.policy is not None else config.get("policy")
    method_names = config.get("methods", ["nmpc", "ppo"] if policy_source else ["nmpc"])
    if not method_names or set(method_names) - {"nmpc", "ppo"}:
        parser.error("methods must select nmpc, ppo, or both")
    if "ppo" in method_names and policy_source is None:
        parser.error("PPO requires a policy path")
    policy_path = resolve_policy_path(policy_source) if "ppo" in method_names else None
    methods = []
    if "nmpc" in method_names:
        methods.append(
            ComparisonMethod(
                "nmpc", controller_factory=nmpc_controller_factory(controllers.nmpc)
            )
        )
    if policy_path is not None:
        methods.append(ComparisonMethod("ppo", policy=load_policy(policy_path)))

    cases: list[tuple[Scenario, str, tuple[ResolvedEpisode, ...], list[float]]] = []
    for label, values in config["routes"].items():
        scenario = _route(label, values, Path(config["task_path"]))
        direction = -1 if values["direction"] < 0 else 1
        offsets = [offset * direction * (-1) ** index for index in range(count)]
        pairs = [
            resolve_tracking_pair(scenario, seed + i, m, mirror_start=direction < 0)
            for i, m in enumerate(offsets)
        ]
        nominal, perturbed = zip(*pairs, strict=True)
        cases.extend(
            (
                (scenario, "nominal", nominal, [0.0] * count),
                (scenario, "offset", perturbed, offsets),
            )
        )

    purpose = args.purpose or config.get("purpose", "docking-baseline-pilot")
    experiment_id = new_experiment_id(purpose, method="comparison")
    settings = args.output_root / "configs" / "experiments" / f"{experiment_id}.yaml"
    results = args.output_root / "results" / experiment_id
    artifacts = args.output_root / "artifacts" / experiment_id / "trajectories"
    results.mkdir(parents=True, exist_ok=False)
    settings.parent.mkdir(parents=True, exist_ok=True)
    with settings.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(
            {
                "source": args.config.as_posix(),
                "matrix": matrix_path,
                "seed": seed,
                "max_episode_steps": limit,
                "controllers": controllers.to_dict(),
                "methods": [method.name for method in methods],
                "policy": None if policy_path is None else policy_path.as_posix(),
                "policy_sha256": file_sha256(policy_path),
                "cases": [
                    dict(
                        scenario=scenario.to_dict(),
                        start=condition,
                        lateral_offsets_m=offsets,
                        resolved_episodes=[episode.to_dict() for episode in frozen],
                    )
                    for scenario, condition, frozen, offsets in cases
                ],
            },
            stream,
            sort_keys=False,
        )
    manifest = {
        "experiment_id": experiment_id,
        "status": "running",
        "started": _timestamp(),
        "configuration": settings.relative_to(args.output_root).as_posix(),
        "runtime": runtime_summary(),
        "backends": list(backends),
        "methods": [method.name for method in methods],
        "versions": _package_versions(),
        "git": _git_revision(),
        "mujoco_tuning": _mujoco_tuning("3d" if "3d" in backends else "2d"),
        "recovery_corridor_m": RECOVERY_ERROR_M,
        "recovery_hold_s": RECOVERY_HOLD_S,
        "tracking_directory": artifacts.relative_to(args.output_root).as_posix(),
    }
    manifest_path = results / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(f"Evidence: {results}", flush=True)
    try:
        cells = []
        for scenario, condition, frozen, offsets in cases:
            traces = artifacts / scenario.name / condition
            runs = run_controlled_comparison(
                scenario,
                tuple(methods),
                backends=backends,
                episodes=count,
                seed=seed,
                max_episode_steps=limit,
                resolved=frozen,
                tracking_directory=traces,
            )
            for run in runs:
                label = dict(
                    route=scenario.name,
                    start=condition,
                    method=run.method,
                    backend=run.backend,
                )
                _append_rows(
                    results / "metrics.csv",
                    [
                        dict(**label, initial_offset_m=m, **r.to_dict())
                        for m, r in zip(offsets, run.results, strict=True)
                    ],
                )
                successes = [r.maneuver_time for r in run.results if r.success]
                trace = traces / f"{run.method}-{run.backend}.csv"
                cell = dict(
                    **label,
                    **summarize(run.results),
                    **_trace_summary(trace, condition == "offset"),
                    mean_successful_maneuver_s=mean(successes) if successes else None,
                )
                cells.append(cell)
                print(
                    f"{scenario.name} / {condition} / {run.method} / {run.backend}: "
                    f"{len(successes)}/{count} docks | "
                    f"p95 {cell['controller_p95_ms']:.1f} ms | "
                    f"{cell['solve_failures']} solve failures",
                    flush=True,
                )
        (results / "summary.json").write_text(
            json.dumps(cells, indent=2) + "\n", encoding="utf-8"
        )
        # Outcome keys vary by cell. Use their union to retain every failure count.
        columns = list(dict.fromkeys(key for cell in cells for key in cell))
        with (results / "scorecard.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(cells)
    except KeyboardInterrupt:
        manifest.update(status="stopped", finished=_timestamp())
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )
        return 130
    except Exception as error:
        manifest.update(status="failed", error=str(error), finished=_timestamp())
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )
        raise
    manifest.update(status="complete", finished=_timestamp())
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
