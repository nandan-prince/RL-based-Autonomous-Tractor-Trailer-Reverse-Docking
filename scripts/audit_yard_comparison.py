"""Recompute the presentation table and reproduce the three open-yard NMPC misses."""

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from math import degrees, isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.evaluation.episodes import resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.training.methods import nmpc_controller_factory

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/20261208-1410_comparison_maneuver-feature-ladder"
DATA = ROOT / "reports/presentation/data"
CONTROLLERS = {
    "Policy 1": ("b0r", "ppo"),
    "Policy 2": ("b3", "ppo"),
    "Maneuver NMPC": ("b2", "nmpc"),
}


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(path, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def replay_miss(archived):
    source = Scenario.load(ROOT / "configs/scenarios/yard_maneuver_heldout_p_v1.yaml")
    scenario = replace(source, obstacle_layouts=())
    seed = int(archived["seed"])
    episode = resolve_episode(scenario, seed)
    assert all(
        isclose(actual, float(archived[key]), abs_tol=1e-9)
        for actual, key in (
            (episode.tractor_pose.x, "start_x"),
            (episode.tractor_pose.y, "start_y"),
            (episode.trailer_yaw, "start_trailer_yaw"),
        )
    )
    config = ControllerConfigurations.load(
        ROOT / "configs/controllers/maneuver_controllers_v1.yaml"
    ).nmpc
    (result,) = run_docking_test(
        scenario,
        None,
        controller_factory=nmpc_controller_factory(config),
        resolved_episodes=(episode,),
        max_episode_steps=1500,
    )
    assert result.stalled and not result.success
    assert result.outcome == archived["outcome"] and result.steps == int(
        archived["steps"]
    )
    assert result.solve_failures == int(archived["solve_failures"])
    for measured, key in (
        (result.final_longitudinal_error, "longitudinal"),
        (result.final_lateral_error, "lateral"),
        (result.final_yaw_error, "yaw"),
    ):
        assert isclose(measured, float(archived[key]), abs_tol=1e-8)
    return {
        "seed": seed,
        "outcome": result.outcome,
        "stalled": result.stalled,
        "steps": result.steps,
        "time_s": round(result.maneuver_time, 1),
        "lateral_error_m": round(result.final_lateral_error, 6),
        "longitudinal_error_m": round(result.final_longitudinal_error, 6),
        "trailer_heading_error_deg": round(degrees(result.final_yaw_error), 5),
        "solve_failures": result.solve_failures,
        "planner_fallback": result.planner_fallback,
        "archived_fingerprint": archived["episode_fingerprint"],
        "replay_fingerprint": result.episode_fingerprint,
    }


def main():
    episode_rows = rows(STUDY / "episodes_test.csv")
    selection = (STUDY / "frozen_choice.txt").read_text(encoding="utf-8")
    for name in ("ladder_b0r_fixed_speed_new_reward", "ladder_b3_obstacle_training"):
        with ZipFile(ROOT / "models" / f"{name}.dockpolicy.zip") as bundle:
            checksum = sha256(bundle.read("policy.zip")).hexdigest()
        assert checksum in selection
    reported = {
        (row["condition"], row["rung"], row["method"]): row
        for row in rows(DATA / "yard_policy_comparison.csv")
    }
    audited = []
    misses = []
    for condition in ("open", "obst", "hard"):
        shared_starts = []
        for controller, (rung, method) in CONTROLLERS.items():
            key = (condition, rung, method)
            cell = [
                row
                for row in episode_rows
                if (row["condition"], row["rung"], row["method"]) == key
            ]
            starts = {
                row["seed"]: tuple(
                    row[field]
                    for field in ("layout", "start_x", "start_y", "start_trailer_yaw")
                )
                for row in cell
            }
            assert len(cell) == len(starts) == 100
            shared_starts.append(starts)
            docks = [row for row in cell if row["success"] == "True"]
            duration = mean(float(row["time"]) for row in docks)
            assert len(docks) == int(reported[key]["successes"])
            assert isclose(
                duration, float(reported[key]["mean_time_s_successes"]), abs_tol=0.005
            )
            audited.append(
                {
                    "condition": condition,
                    "controller": controller,
                    "episodes": len(cell),
                    "obstacle_layouts_sampled": len(
                        {row["layout"] for row in cell} - {""}
                    ),
                    "docks": len(docks),
                    "mean_dock_time_s": f"{duration:.5f}",
                }
            )
            if key == ("open", "b2", "nmpc"):
                misses = [row for row in cell if row["success"] != "True"]
        assert shared_starts[0] == shared_starts[1] == shared_starts[2]
    save(DATA / "yard_policy_audit.csv", audited)
    with ProcessPoolExecutor(max_workers=3) as pool:
        verification = list(pool.map(replay_miss, misses))
    save(DATA / "yard_open_nmpc_stall_audit.csv", verification)
    print(
        f"Verified {len(audited)} table cells and replayed {len(verification)} stalls."
    )


if __name__ == "__main__":
    main()
