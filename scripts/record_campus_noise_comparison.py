"""Select a paired noisy campus replay and render the measured outcomes."""

import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from math import hypot, radians
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import yaml
from export_service_center_demo import camera_for, render_model
from PIL import Image, ImageDraw, ImageFont
from view_quarter_arc_live import (
    ROOT,
    CampusServiceCenter,
    ControllerContext,
    Placement,
    Point2D,
    open_episode,
    plan_placement,
)

from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.paths.reference import ReferencePath
from trailer_docking.visualization.render3d import MujocoFrameRenderer


def open_run(config, yard, placement, path, seed, name):
    position, heading, hitch = config["measurement_noise_std_m_deg_deg"]
    return open_episode(
        {"nmpc": "3", "ppo": "2"}[name],
        "positive",
        placement=placement,
        path=path,
        seed=seed,
        yard=yard,
        parked_collisions=config["parked_collisions"],
        noise_std=(position, radians(heading), radians(hitch)),
        observer_gain=config["observer_gain"],
    )


def rollout(config, yard, placement, path, seed, name):
    clock = perf_counter()
    _, env, observation, controller = open_run(
        config, yard, placement, path, seed, name
    )
    task = env.task_env
    simulator = task.simulator
    true_start = env.state.tractor_pose
    measured = task.measured_state
    start = [true_start.x, true_start.y, true_start.yaw, env.state.trailer_pose.yaw]
    estimate = [
        measured.tractor_pose.x,
        measured.tractor_pose.y,
        measured.tractor_pose.yaw,
        measured.articulation_angle,
    ]
    coordinates = [simulator.data.qpos.copy()]
    speeds = [env.state.longitudinal_speed]
    remaining = [task.tracking.progress]
    try:
        for step in range(env.built.task.max_episode_steps):
            context = ControllerContext(
                observation=observation,
                state=task.measured_state,
                path=env.reference_path,
                tracking=task.measured_tracking,
                vehicle=env.built.vehicle,
                step_index=task.episode_steps,
            )
            observation, _, terminated, truncated, info = env.step(
                controller.act(context)
            )
            coordinates.append(simulator.data.qpos.copy())
            speeds.append(env.state.longitudinal_speed)
            remaining.append(task.tracking.progress)
            if name == "nmpc" and (step + 1) % 400 == 0:
                print(
                    f"NMPC seed {seed}: {env.state.simulation_time:.1f} s simulated",
                    flush=True,
                )
            if terminated or truncated:
                break
        state = env.state
        tail = env.built.vehicle.trailer.rear_face(state.trailer_pose)
        goal = env.built.dock.geometry.target_position
        outcome = "stalled" if info.get("stalled") else info["termination_reason"]
        return {
            "controller": name,
            "seed": seed,
            "outcome": outcome,
            "terminal_reason": info["termination_reason"],
            "steps": task.episode_steps,
            "time_s": state.simulation_time,
            "tail_to_goal_m": hypot(tail.x - goal.x, tail.y - goal.y),
            "route_remaining_m": remaining[-1],
            "solve_failures": getattr(controller, "solve_failures", None),
            "wall_seconds": perf_counter() - clock,
            "initial_true_state": start,
            "initial_estimate": estimate,
        }, {"qpos": coordinates, "speed": speeds, "remaining": remaining}
    finally:
        env.close()


def screen(config, results, artifacts):
    results.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    manifest = {
        "status": "screening",
        "config": config,
        "trials": [],
        "selected": None,
        "checkpoint_sha256": hashlib.sha256(
            (ROOT / config["ppo_checkpoint"]).read_bytes()
        ).hexdigest(),
    }
    manifest_path = results / "manifest.json"

    def update_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    try:
        update_manifest()
        for case in config["cases"]:
            yard = CampusServiceCenter.load(ROOT / config["layout"], case["door"])
            x, y, yaw, hitch = case["start_tail_site_m_deg"]
            placement = Placement(Point2D(x, y), radians(yaw), radians(hitch)).at_door(
                yard
            )
            _, env, _, _ = open_episode("2", "positive", yard=yard)
            try:
                path = plan_placement(env.built, placement, yard).path
            finally:
                env.close()
            print(
                f"{case['id']} | {path.length:.2f} m | Door {yard.target_door:02d}",
                flush=True,
            )
            for seed in config["seeds"]:
                pair = {}
                traces = {}
                for name in ("ppo", "nmpc"):
                    row, trace = rollout(config, yard, placement, path, seed, name)
                    pair[name], traces[name] = row, trace
                    manifest["trials"].append({"case": case["id"], **row})
                    update_manifest()
                    print(
                        name,
                        seed,
                        row["outcome"],
                        f"{row['time_s']:.1f} s ({row['wall_seconds']:.1f} s wall)",
                        flush=True,
                    )
                    if name == "ppo" and row["outcome"] != "success":
                        break
                if "nmpc" not in pair:
                    continue
                assert (
                    pair["nmpc"]["initial_true_state"]
                    == pair["ppo"]["initial_true_state"]
                )
                assert (
                    pair["nmpc"]["initial_estimate"] == pair["ppo"]["initial_estimate"]
                )
                if pair["nmpc"]["outcome"] not in ("stalled", "collision"):
                    continue
                manifest["selected"] = {
                    "case": case,
                    "seed": seed,
                    "length_m": path.length,
                    "route": [[point.x, point.y] for point in path.points],
                    "directions": list(path.directions),
                    "outcomes": pair,
                }
                for name, trace in traces.items():
                    np.savez_compressed(artifacts / f"{name}.npz", **trace)
                manifest["status"] = "selected"
                return
        manifest["status"] = "no_matching_pair"
    except Exception:
        manifest["status"] = "failed"
        raise
    finally:
        update_manifest()
        rows = manifest["trials"]
        if rows:
            with (results / "screening.csv").open("w", newline="") as file:
                fields = [key for key in rows[0] if not key.startswith("initial_")]
                writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)


def record(results, artifacts, output):
    manifest = json.loads((results / "manifest.json").read_text())
    chosen = manifest["selected"]
    if chosen is None:
        raise ValueError("The screen must find a qualifying pair before recording.")
    config, case, seed = manifest["config"], chosen["case"], chosen["seed"]
    yard = CampusServiceCenter.load(ROOT / config["layout"], case["door"])
    x, y, yaw, hitch = case["start_tail_site_m_deg"]
    placement = Placement(Point2D(x, y), radians(yaw), radians(hitch)).at_door(yard)
    path = ReferencePath(
        tuple(Point2D(*p) for p in chosen["route"]), tuple(chosen["directions"])
    )
    output.mkdir(parents=True)
    labels = {"nmpc": "NMPC", "ppo": "Policy 2 PPO"}
    status_words = {"stalled": "Stalled", "collision": "Collision", "success": "Docked"}
    position, heading, _ = config["measurement_noise_std_m_deg_deg"]

    with ExitStack() as stack:
        _, env, _, _ = open_run(config, yard, placement, path, seed, "ppo")
        stack.callback(env.close)
        model, data = render_model(env, yard)
        renderer = MujocoFrameRenderer(model, width=1440, height=810)
        stack.callback(renderer.close)
        horizon_camera = camera_for(yard.cameras()["terminal_aerial"])
        dock_camera = camera_for(yard.cameras()["door_side"])
        font = ImageFont.load_default(size=22)
        combined_path = output / "01_nmpc_then_02_ppo.mp4"
        combined = stack.enter_context(MP4Recorder(combined_path, fps=20))
        dt = env.built.vehicle.timing.controller_period
        tail_site = model.site("docking_point").id

        def frame(qpos, camera, name, detail):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            rgb = Image.fromarray(renderer.render(data, path.points, camera=camera))
            draw = ImageDraw.Draw(rgb)
            draw.rectangle((0, 0, rgb.width, 44), fill="#102331")
            draw.rectangle((0, rgb.height - 42, rgb.width, rgb.height), fill="#102331")
            draw.text(
                (20, 10),
                f"{labels[name]}  |  Door {yard.target_door:02d}  |  4x playback",
                font=font,
                fill="#ebf3f6",
            )
            draw.text((20, rgb.height - 33), detail, font=font, fill="#ebf3f6")
            draw.text(
                (rgb.width - 20, 10),
                f"Gaussian SD {position:.2f} m / {heading:g}°  |  Seed {seed}",
                anchor="ra",
                font=font,
                fill="#ebf3f6",
            )
            return np.asarray(rgb)

        for index, name in enumerate(("nmpc", "ppo"), 1):
            with (
                np.load(artifacts / f"{name}.npz") as trace,
                MP4Recorder(output / f"{index:02d}_{name}.mp4", fps=20) as clip,
            ):
                coordinates, speeds, remaining = (
                    trace["qpos"],
                    trace["speed"],
                    trace["remaining"],
                )
                outcome = chosen["outcomes"][name]
                start = frame(
                    coordinates[0],
                    horizon_camera,
                    name,
                    f"Matched route {path.length:.1f} m  |  Fixed-gain observer",
                )
                for _ in range(35):
                    clip.append(start)
                    combined.append(start)
                indices = list(range(0, len(coordinates), 2))
                if indices[-1] != len(coordinates) - 1:
                    indices.append(len(coordinates) - 1)
                for step in indices:
                    data.qpos[:] = coordinates[step]
                    mujoco.mj_forward(model, data)
                    x, y, _ = data.site_xpos[tail_site]
                    camera = (
                        dock_camera
                        if remaining[step] < 16
                        else camera_for(((x - 4, y, 1.2), 41, 144, -46))
                    )
                    title = (
                        status_words[outcome["outcome"]]
                        if step == len(coordinates) - 1
                        else "Tracking"
                    )
                    detail = (
                        f"{title}  |  {step * dt:.1f} s simulated  |  "
                        f"{speeds[step]:+.2f} m/s  |  "
                        f"{remaining[step]:.1f} m route remaining"
                    )
                    rgb = frame(coordinates[step], camera, name, detail)
                    clip.append(rgb)
                    combined.append(rgb)
                    if step and step % 800 == 0:
                        print(
                            f"Rendering {labels[name]} at {step * dt:.0f} s", flush=True
                        )
                clip.hold_last(2.5)
                combined.hold_last(2.5)
                print(f"Recorded {name}: {clip.frame_count} frames", flush=True)
    info = {
        "media": str(output.relative_to(ROOT)),
        "combined": str(combined_path.relative_to(ROOT)),
        "outcomes": chosen["outcomes"],
        "route_length_m": path.length,
    }
    (output / "comparison.json").write_text(json.dumps(info, indent=2) + "\n")
    (results / "summary.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "record"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/20261210-0833_campus_high-noise-paired-demo.yaml"
        ),
    )
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text())
    ident = config["experiment_id"]
    results, artifacts = ROOT / "results" / ident, ROOT / "artifacts" / ident
    output = ROOT / "reports/presentation/media" / ident
    if args.stage == "screen":
        screen(config, results, artifacts)
    else:
        record(results, artifacts, output)


if __name__ == "__main__":
    main()
