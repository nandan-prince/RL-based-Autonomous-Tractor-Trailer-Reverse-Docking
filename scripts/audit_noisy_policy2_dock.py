"""Diagnose dock collisions on the frozen noisy 2D/3D presentation example."""

import csv
from collections import Counter
from hashlib import sha256
from math import degrees
from pathlib import Path
from subprocess import check_output

import yaml

from trailer_docking.evaluation.episodes import ResolvedEpisode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.safety.collision import dock_wall_polygons
from trailer_docking.simulators.mujoco.builder import DOCK_WALL_GEOMS
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("configs/experiments/20261209-2319_ppo_noise_wall_diagnostic.yaml")


def yaml_from(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


class OpenSideMujocoEnv(ScenarioDockingEnv):
    """Leave the shared classifier intact while disabling physical side contacts."""

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        model = self.task_env.simulator.model
        for name in DOCK_WALL_GEOMS[1:]:
            geom = model.geom(name)
            geom.contype[0] = geom.conaffinity[0] = 0
        return observation, info


def trial(case, scenario, episode, bundle, backend, env_class):
    env = None
    states = []
    physical_contacts = Counter()

    def create(*args, **kwargs):
        nonlocal env
        env = env_class(*args, **kwargs)
        return env

    def capture(state):
        states.append(state)
        if backend != "3d":
            return
        sim = env.task_env.simulator
        for contact in sim.data.contact:
            a, b = (
                sim.model.geom(int(index)).name
                for index in (contact.geom1, contact.geom2)
            )
            if contact.dist <= 0:
                for name in (a, b):
                    if name in DOCK_WALL_GEOMS:
                        physical_contacts[name] += 1

    (result,) = run_docking_test(
        scenario,
        bundle.load_policy(),
        backend=backend,
        resolved_episodes=(episode,),
        max_episode_steps=case["max_episode_steps"],
        environment_factory=create,
        on_state=capture,
    )
    dock = env.built.dock.geometry
    status = env.task_env.status
    footprint = env.built.vehicle.trailer.footprint(states[-1].trailer_pose)
    return {
        "backend": backend,
        "outcome": result.outcome,
        "time_s": round(result.maneuver_time, 1),
        "steps": result.steps,
        "task_collision_contacts": " | ".join(status.collision.contacts),
        "wall_contacts_observed_at_control_ticks": dict(physical_contacts),
        "trailer_inside_usable_bay": status.trailer_completely_inside,
        "trailer_footprint_min_x_m": round(min(point.x for point in footprint), 6),
        "rear_wall_safety_boundary_x_m": dock.collision_margin,
        "longitudinal_error_m": round(result.final_longitudinal_error, 6),
        "lateral_error_m": round(result.final_lateral_error, 6),
        "trailer_heading_error_deg": round(degrees(result.final_yaw_error), 5),
    }


def main():
    config = yaml_from(CONFIG)
    source = yaml_from(config["source_comparison"])
    case = next(
        item
        for item in yaml_from(source["frozen_cases"])
        if item["case"] == source["case"]
    )
    scenario = Scenario.from_dict(case["scenario"])
    episode = ResolvedEpisode.from_dict(case["episode"])
    bundle = load_bundle(ROOT / source["policy2_checkpoint"])
    assert (
        sha256(bundle.policy_bytes).hexdigest() == source["policy2_checkpoint_sha256"]
    )
    assert episode.seed == config["seed"]
    rows = []
    for name, backend, factory in (
        ("gymnasium_baseline", "2d", ScenarioDockingEnv),
        ("mujoco_baseline", "3d", ScenarioDockingEnv),
        ("mujoco_disable_side_wall_contacts", "3d", OpenSideMujocoEnv),
    ):
        row = {
            "trial": name,
            **trial(case, scenario, episode, bundle, backend, factory),
        }
        rows.append(row)
        print(row, flush=True)
    result_dir = ROOT / "results" / config["experiment_id"]
    result_dir.mkdir()
    dock = scenario.build().dock.geometry
    manifest = {
        "experiment_id": config["experiment_id"],
        "status": "complete",
        "config": str(CONFIG),
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "episode_fingerprint": episode.episode_fingerprint,
        "checkpoint_sha256": source["policy2_checkpoint_sha256"],
        "shared_case_geometry": list(dock_wall_polygons(dock)),
        "results": rows,
    }
    (result_dir / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    with (result_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
