"""Score feature-ladder systems on the three common test conditions.

Reproduces ``results/20261208-1410_comparison_maneuver-feature-ladder``
(decision D-036) from the tracked policy bundles in ``models/``.

Each SPEC names a rung and a method::

    b2:nmpc                         maneuver NMPC on rung B2
    b0:lqr                          fixed-speed LQR on rung B0
    b4:ppo=models/yard_maneuver_ppo_selected.dockpolicy.zip

Rungs: ``b0`` fixed reverse speed, predefined entry path, original yard
reward; ``b0r`` the same with the redesigned reward; ``b1`` adds the speed
action; ``b2``, ``b3``, ``b4`` add planned routes (they differ only in how
the PPO policy was trained). Conditions: ``open`` (held-out starts, no
obstacles), ``obst`` (held-out obstacle layouts), ``hard`` (second hard
test layouts, wide starts).

Run from the repository root. ``--all`` scores every row of the report's
ladder table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

BASE = {
    "open": "yard_maneuver_heldout_p_v1",
    "obst": "yard_maneuver_heldout_p_v1",
    "hard": "yard_maneuver_test2_s_v1",
}
STEP_LIMIT = {"open": 1500, "obst": 1500, "hard": 2500}
PREDEFINED_PATH = "entry"
CHUNK = 10  # episodes per worker job; fixed so episode seeds are reproducible
ALL_SPECS = (
    "b0:nmpc",
    "b0:lqr",
    "b1:nmpc",
    "b1:lqr",
    "b2:nmpc",
    "b2:lqr",
    "b0:ppo=models/ladder_b0_fixed_speed_original_reward.dockpolicy.zip",
    "b0r:ppo=models/ladder_b0r_fixed_speed_new_reward.dockpolicy.zip",
    "b1:ppo=models/ladder_b1_speed_action.dockpolicy.zip",
    "b2:ppo=models/ladder_b2_planned_routes.dockpolicy.zip",
    "b3:ppo=models/ladder_b3_obstacle_training.dockpolicy.zip",
    "b4:ppo=models/yard_maneuver_ppo_selected.dockpolicy.zip",
)


def build_scenario(condition: str, rung: str) -> Any:
    """The test scenario of one condition, configured as one rung's system."""

    from trailer_docking.evaluation.scenarios import Scenario

    scenario = Scenario.load(Path("configs/scenarios") / f"{BASE[condition]}.yaml")
    if condition == "open":
        scenario = replace(scenario, obstacle_layouts=(), obstacles=())
    tasks = "configs/environments/"
    task_path = type(scenario.task_path)
    if rung == "b0":
        scenario = replace(
            scenario,
            action_mode="fixed_reverse",
            planner=PREDEFINED_PATH,
            task_path=task_path(tasks + "service_center_gymnasium_v1.yaml"),
        )
    else:
        task = (
            "service_center_maneuver_s_v1.yaml"
            if condition == "hard"
            else ("service_center_maneuver_p_v1.yaml")
        )
        scenario = replace(scenario, task_path=task_path(tasks + task))
        if rung == "b0r":
            scenario = replace(
                scenario, action_mode="fixed_reverse", planner=PREDEFINED_PATH
            )
        elif rung == "b1":
            scenario = replace(scenario, planner=PREDEFINED_PATH)
    return replace(scenario, name=f"ladder-{condition}-{rung}")


def _load(source: str) -> Any:
    from trailer_docking.training.bundle import load_bundle
    from trailer_docking.training.evaluate import load_policy

    if source.endswith(".dockpolicy.zip"):
        return load_bundle(source).load_policy()
    return load_policy(source)


def run_job(job: tuple[str, str, str, int, int, int]) -> list[dict[str, Any]]:
    out, condition, spec, seed, start, count = job
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TRAILER_DOCKING_ROUTE_CACHE"] = str(Path(out) / "routes" / condition)
    import torch

    torch.set_num_threads(1)
    from trailer_docking.evaluation.episodes import resolve_episodes
    from trailer_docking.training import methods
    from trailer_docking.training.evaluate import run_docking_test

    rung, method = spec.split(":", 1)
    name, source = method.split("=", 1) if "=" in method else (method, None)
    scenario = build_scenario(condition, rung)
    episodes = resolve_episodes(scenario, episodes=count, seed=seed + start)
    options: dict[str, Any] = {
        "episodes": count,
        "max_episode_steps": STEP_LIMIT[condition],
        "resolved_episodes": episodes,
    }
    if source:
        results = run_docking_test(scenario, _load(source), **options)
    else:
        factory = (
            methods.nmpc_controller_factory()
            if name == "nmpc"
            else methods.lqr_controller_factory()
        )
        results = run_docking_test(
            scenario, None, controller_factory=factory, **options
        )
    rows = []
    for result, episode in zip(results, episodes, strict=True):
        pose = episode.tractor_pose
        x, y = (pose[0], pose[1]) if isinstance(pose, tuple) else (pose.x, pose.y)
        rows.append(
            {
                "condition": condition,
                "rung": rung,
                "method": name,
                "seed": result.episode_seed,
                "layout": episode.obstacle_layout,
                "outcome": result.outcome,
                "success": result.success,
                "steps": result.steps,
                "lateral": result.final_lateral_error,
                "longitudinal": result.final_longitudinal_error,
                "yaw": result.final_yaw_error,
                "max_articulation": result.max_abs_articulation,
                "time": result.maneuver_time,
                "path_length": result.path_length,
                "steering_rate_rms": result.steering_rate_rms,
                "solve_failures": result.solve_failures,
                "policy_ms": result.mean_policy_time_ms,
                "stalled": result.stalled,
                "planner_fallback": result.planner_fallback,
                "episode_fingerprint": result.episode_fingerprint,
                "start_x": x,
                "start_y": y,
                "start_trailer_yaw": episode.trailer_yaw,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("specs", nargs="*", metavar="SPEC")
    parser.add_argument("--all", action="store_true", help="every row of the table")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--conditions", default="open,obst,hard")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    specs = list(ALL_SPECS) if arguments.all else arguments.specs
    if not specs:
        parser.error("give at least one SPEC or --all")
    conditions = arguments.conditions.split(",")
    unknown = [name for name in conditions if name not in BASE]
    if unknown:
        parser.error(f"unknown conditions: {unknown}")
    target = arguments.output / "episodes.csv"
    if target.exists():
        parser.error(f"{target} exists; results are never overwritten")
    arguments.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            str(arguments.output),
            condition,
            spec,
            arguments.seed,
            start,
            min(CHUNK, arguments.episodes - start),
        )
        for spec in specs
        for condition in conditions
        for start in range(0, arguments.episodes, CHUNK)
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(arguments.workers) as pool:
        for part in pool.map(run_job, jobs):
            rows += part
    with open(target, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        key = f"{row['rung']}:{row['method']}"
        table.setdefault(key, {}).setdefault(row["condition"], []).append(row)
    summary = {
        system: {
            condition: {
                "episodes": len(group),
                "successes": sum(bool(row["success"]) for row in group),
                "outcomes": dict(Counter(row["outcome"] for row in group)),
            }
            for condition, group in by_condition.items()
        }
        for system, by_condition in table.items()
    }
    (arguments.output / "summary.json").write_text(
        json.dumps({"seed": arguments.seed, "systems": summary}, indent=1)
    )
    for system, by_condition in summary.items():
        print(
            system,
            " | ".join(
                f"{condition} {cell['successes']}/{cell['episodes']}"
                for condition, cell in by_condition.items()
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
