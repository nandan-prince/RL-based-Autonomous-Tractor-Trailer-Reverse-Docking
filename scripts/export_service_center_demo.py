"""Export a seeded service-center rollout and matched legacy/yard views."""

import argparse
import json
from contextlib import ExitStack
from math import radians
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from view_quarter_arc_live import (
    ROOT,
    SEED,
    ControllerContext,
    Placement,
    Point2D,
    ServiceCenter,
    check_model,
    open_episode,
    plan_placement,
    style_service_center,
    style_truck,
)

from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.simulators.mujoco.service_center_campus import (
    CampusServiceCenter,
    style_campus,
)
from trailer_docking.visualization.render3d import MujocoFrameRenderer


def render_model(env, yard=None):
    sim = env.task_env.simulator
    built = env.built
    scene = ET.fromstring(sim.xml)
    style_truck(scene, built.vehicle)
    if isinstance(yard, CampusServiceCenter):
        style_campus(scene, yard, built.vehicle, built.dock, True)
    elif yard is not None:
        style_service_center(scene, yard, built.vehicle, built.dock, True)
    ET.SubElement(scene.find("visual"), "global", offwidth="1920", offheight="1080")
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    check_model(sim.model, model, built.obstacles)
    return model, mujoco.MjData(model)


def camera_for(spec):
    target, distance, azimuth, elevation = spec
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def sync_model(model, display, source):
    display.qpos[:] = source.qpos
    display.qvel[:] = source.qvel
    mujoco.mj_forward(model, display)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--campus", action="store_true", help="export the 40-door long run"
    )
    parser.add_argument("--dock-door", type=int, help="override the assigned door")
    parser.add_argument("--record", action="store_true", help="also export a 4x MP4")
    parser.add_argument(
        "--isometric-still",
        action="store_true",
        help="render one full-campus still of the planned start",
    )
    parser.add_argument("--hide-route", action="store_true")
    args = parser.parse_args()
    if args.isometric_still and (not args.campus or args.record):
        parser.error("--isometric-still requires --campus and cannot record a rollout")
    if args.output is None:
        name = "ltl_service_center_40" if args.campus else "ltl_service_center"
        args.output = ROOT / "reports/presentation/figures" / name
    args.output.mkdir(parents=True, exist_ok=True)
    layout = (
        "ltl_service_center_40_v1.yaml" if args.campus else "ltl_service_center_v1.yaml"
    )
    layout_path = ROOT / "configs/environments" / layout
    yard_class = CampusServiceCenter if args.campus else ServiceCenter
    yard = yard_class.load(layout_path, args.dock_door)
    start_pose = yard.demo_start
    if args.campus:
        start_pose = (
            (42.0, -105.0, -90.0, 0.0)
            if yard.frame_yaw == 0.0
            else (-72.0, 105.0, 90.0, 0.0)
        )
    x, y, yaw, articulation = start_pose
    placement = Placement(Point2D(x, y), radians(yaw), radians(articulation))
    if args.campus:
        placement = placement.at_door(yard)
    clock = perf_counter()

    with ExitStack() as stack:
        _, planner_env, _, _ = open_episode("2", "positive", yard=yard, seed=SEED)
        stack.callback(planner_env.close)
        plan_started = perf_counter()
        planned = plan_placement(planner_env.built, placement, yard)
        planning_seconds = perf_counter() - plan_started
        _, env, obs, controller = open_episode(
            "2",
            "positive",
            yard=yard,
            placement=placement,
            path=planned.path,
            seed=SEED,
        )
        stack.callback(env.close)
        built = env.built
        model, data = render_model(env, yard)
        renderer = MujocoFrameRenderer(model, width=1440, height=810)
        stack.callback(renderer.close)
        start = env.task_env.simulator.data
        sync_model(model, data, start)
        route = () if args.hide_route else planned.path.points
        if args.isometric_still:
            center = yard.to_dock(Point2D(-yard.terminal_depth / 2, 0))
            camera = camera_for(((center.x, center.y, 0), 390, 225, -35.2644))
            model.vis.global_.orthographic = 1
            # Orthographic fovy is the vertical span in metres.
            model.vis.global_.fovy = 235
            camera.orthographic = 1
            # Tight depth bounds separate the asphalt from the ground plane.
            model.vis.map.znear = 100 / model.stat.extent
            model.vis.map.zfar = 700 / model.stat.extent
            output = args.output / "yard_terminal_isometric.png"
            Image.fromarray(renderer.render(data, route, camera=camera)).save(output)
            print(output)
            return
        variants = [("yard", renderer, data)]
        if not args.campus:
            _, legacy, _, _ = open_episode("2", "positive", seed=SEED)
            stack.callback(legacy.close)
            old_model, old_data = render_model(legacy)
            old_renderer = MujocoFrameRenderer(old_model, width=1440, height=810)
            stack.callback(old_renderer.close)
            sync_model(old_model, old_data, start)
            variants.append(("legacy", old_renderer, old_data))
        specs = yard.cameras()
        overhead = camera_for(specs["terminal_overhead"])
        overhead.orthographic = 1
        for label in ("terminal_aerial", "dock_approach"):
            camera = camera_for(specs[label])
            for variant, graphics, frame in variants:
                Image.fromarray(graphics.render(frame, route, camera=camera)).save(
                    args.output / f"{variant}_{label}.png"
                )
        Image.fromarray(renderer.render(data, route, camera=overhead)).save(
            args.output / "yard_terminal_overhead.png"
        )

        probe_camera = camera_for(specs["dock_approach"])
        benchmark_start = perf_counter()
        for _ in range(30):
            renderer.render(data, route, camera=probe_camera)
        render_fps = 30 / (perf_counter() - benchmark_start)
        print(f"{model.ngeom} render geoms | 1440x810 offscreen {render_fps:.1f} FPS")
        recorder = (
            stack.enter_context(
                MP4Recorder(args.output / "service_center_policy2.mp4", fps=40)
            )
            if args.record
            else None
        )
        font = ImageFont.load_default(size=22)

        def frame(camera, status):
            rgb = Image.fromarray(renderer.render(data, route, camera=camera))
            draw = ImageDraw.Draw(rgb)
            draw.rectangle((0, 0, rgb.width, 44), fill="#102331")
            draw.text(
                (20, 10),
                f"Policy 2 PPO  |  Service Center  |  Door {yard.target_door:02d}",
                font=font,
                fill="#ebf3f6",
            )
            draw.text(
                (rgb.width - 20, 10), status, anchor="ra", font=font, fill="#ebf3f6"
            )
            return rgb

        if recorder:
            recorder.append(
                np.asarray(frame(camera_for(specs["terminal_aerial"]), "Planned route"))
            )
            recorder.hold_last(2)

        task = env.task_env
        start_run = perf_counter()
        for _ in range(built.task.max_episode_steps):
            context = ControllerContext(
                observation=obs,
                state=task.measured_state,
                path=env.reference_path,
                tracking=task.measured_tracking,
                vehicle=built.vehicle,
                step_index=task.episode_steps,
            )
            obs, _, terminated, truncated, info = env.step(controller.act(context))
            state = env.state
            sync_model(model, data, task.simulator.data)
            if recorder:
                tail = built.vehicle.trailer.rear_face(state.trailer_pose)
                camera = (
                    camera_for(((tail.x - 4, tail.y, 1.2), 39, 144, -46))
                    if task.tracking.progress > 15
                    else camera_for(specs["door_side"])
                )
                status = (
                    "Docked"
                    if info["is_success"]
                    else f"{state.simulation_time:.1f} s simulated  |  4x"
                )
                recorder.append(np.asarray(frame(camera, status)))
            if terminated or truncated:
                break
        run_wall_seconds = perf_counter() - start_run
        if recorder:
            recorder.hold_last(2)
        Image.fromarray(
            renderer.render(data, route, camera=camera_for(specs["door_side"]))
        ).save(args.output / f"yard_door_{yard.target_door:02d}_final.png")
        manifest = {
            "scene": yard.specification_id,
            "layout": str(layout_path.relative_to(ROOT)),
            "controller": "ladder_b3_obstacle_training",
            "seed": SEED,
            "noise": "exact state",
            "parked_collision_mode": "physical",
            "start_tail_pose_m_deg": list(start_pose),
            "start_pose_frame": "site" if args.campus else "assigned dock",
            "target_door": yard.target_door,
            "parked_collision_boxes": len(yard.parked(built.vehicle, built.dock)),
            "collision_boxes_total": len(built.obstacles),
            "render_geoms": model.ngeom,
            "physics_geoms": task.simulator.model.ngeom,
            "planned_length_m": planned.path.length,
            "planned_forward_m": planned.forward_length,
            "planned_reverse_m": planned.reverse_length,
            "direction_changes": planned.gear_changes,
            "planning_seconds": planning_seconds,
            "simulation_time_s": state.simulation_time,
            "rollout_wall_seconds": run_wall_seconds,
            "render_fps_1440x810": render_fps,
            "terminal_reason": info["termination_reason"],
            "success": bool(info["is_success"]),
            "export_wall_seconds": perf_counter() - clock,
        }
        (args.output / "occupancy.json").write_text(
            json.dumps(yard.manifest(built.dock), indent=2) + "\n"
        )
        (args.output / "demo.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        if not info["is_success"]:
            raise SystemExit("The seeded demo ended without docking.")


if __name__ == "__main__":
    main()
