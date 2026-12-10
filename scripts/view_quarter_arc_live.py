"""Compare controllers on fixed or interactively planned routes in MuJoCo."""

import argparse
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import ceil, cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
from queue import SimpleQueue
from subprocess import PIPE, Popen, TimeoutExpired
from threading import Event, Thread
from time import monotonic, sleep
from xml.etree import ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
import yaml
from mujoco_noise_controls import parse_deviation
from render_slide2_mujoco import check_model, style_truck

from trailer_docking.controllers.base import ControllerContext
from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.controllers.ppo import PPOController
from trailer_docking.core.state import Point2D, wrap_angle
from trailer_docking.environments.task import evaluate_task, route_options
from trailer_docking.evaluation.episodes import resolve_episode
from trailer_docking.evaluation.scenarios import Scenario, assembled_start
from trailer_docking.paths.kinematic_planner import (
    DEFAULT_SETTINGS,
    KinematicPlanningError,
    plan_kinematic_route,
)
from trailer_docking.simulators.mujoco.service_center import (
    ServiceCenter,
    style_service_center,
)
from trailer_docking.simulators.mujoco.service_center_campus import (
    CampusServiceCenter,
    style_campus,
)
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.methods import nmpc_controller_factory
from trailer_docking.visualization.viewer import draw_route_3d

ROOT = Path(__file__).resolve().parents[1]
SEED = 500000
PLAYBACK = 2.0
SPEED_HISTORY_SECONDS = 12.0
TRACKING_PLOTS = (
    ("Tractor yaw error (deg)", 2.0),
    ("Trailer yaw error (deg)", 2.0),
    ("Trailer offset (m)", 0.10),
)
# Limit the straight connector to the searched route on interactive placements.
PLACEMENT_PLANNER_SETTINGS = replace(DEFAULT_SETTINGS, start_join_fraction=0.5)
CAMPUS_RETRY_SETTINGS = replace(PLACEMENT_PLANNER_SETTINGS, heuristic_weight=6.0)
NOISE_STUDY = (
    ROOT / "configs/experiments/20261205-0026_comparison_maneuver-robustness.yaml"
)
CONTROLLERS = {
    "1": ("Policy 1 PPO | fixed reverse", "ladder_b0r_fixed_speed_new_reward"),
    "2": ("Policy 2 PPO | learned speed", "ladder_b3_obstacle_training"),
    "3": ("Maneuver NMPC", None),
    "4": ("B4 PPO | hard-layout fine-tune", "yard_maneuver_ppo_selected"),
}
SIDES = ("positive", "negative")
ESCAPE = 256
DOWN_ARROW = 264
TRANSLATION_KEYS = {262: (0, -1), 263: (0, 1), 265: (1, 0), 267: (-1, 0)}
# MuJoCo also handles key events. These digits avoid its visualization and
# render shortcuts, including Wireframe (W) and Static Body (D).
ROTATIONS = {"6": (-15, 0), "7": (15, 0), "8": (0, -5), "9": (0, 5)}


@dataclass(frozen=True)
class Placement:
    tail: Point2D
    yaw: float
    hitch: float

    @classmethod
    def from_state(cls, env):
        state = env.state
        tail = env.built.vehicle.trailer.rear_face(state.trailer_pose)
        return cls(tail, state.trailer_pose.yaw, state.articulation_angle)

    def start(self, vehicle):
        return assembled_start(vehicle.geometry, self.tail, self.yaw, self.hitch)

    def at_site(self, yard):
        return replace(
            self,
            tail=yard.to_site(self.tail),
            yaw=wrap_angle(self.yaw + yard.frame_yaw),
        )

    def at_door(self, yard):
        return replace(
            self,
            tail=yard.to_dock(self.tail),
            yaw=wrap_angle(self.yaw - yard.frame_yaw),
        )

    def adjusted(self, key, choice, hitch_limit):
        dx, dy = TRANSLATION_KEYS.get(key, (0, 0))
        yaw, hitch = ROTATIONS.get(choice, (0, 0))
        return Placement(
            Point2D(self.tail.x + dx, self.tail.y + dy),
            wrap_angle(self.yaw + radians(yaw)),
            max(-hitch_limit, min(hitch_limit, self.hitch + radians(hitch))),
        )


def placement_state(built, placement, yard=None):
    vehicle, dock = built.vehicle, built.dock.geometry
    limit = vehicle.limits.articulation_soft_abs_max
    if abs(placement.hitch) > limit + 1e-12:
        raise ValueError(f"hitch angle exceeds {degrees(limit):g} degrees")
    pose, yaw = placement.start(vehicle)
    state = vehicle.geometry.assembled_state(pose, yaw)
    bounds = (
        yard.bounds()
        if isinstance(yard, CampusServiceCenter)
        else (route_options(vehicle, dock, built.task, pose)["bounds"])
    )
    status = evaluate_task(state, vehicle, dock, *bounds, built.obstacles)
    if status.reason is not None:
        if status.success:
            raise ValueError(
                "Trailer is already in the bay. Move it to plan an approach."
            )
        raise ValueError(f"Start pose is invalid ({status.reason.replace('_', ' ')}).")
    return state, bounds


def plan_placement(built, placement, yard=None, *, should_cancel=None):
    """Run Hybrid A* from the exact placed pose."""
    vehicle, dock = built.vehicle, built.dock.geometry
    state, bounds = placement_state(built, placement, yard)

    def plan(settings):
        return plan_kinematic_route(
            vehicle.geometry,
            dock,
            state,
            built.obstacles,
            bounds=bounds,
            limits_steering=vehicle.limits.steering_angle_abs_max,
            limits_articulation=vehicle.limits.articulation_soft_abs_max,
            settings=settings,
            should_cancel=should_cancel,
        )

    try:
        return plan(PLACEMENT_PLANNER_SETTINGS)
    except KinematicPlanningError:
        if isinstance(yard, CampusServiceCenter):
            try:
                return plan(CAMPUS_RETRY_SETTINGS)
            except KinematicPlanningError:
                pass
        return plan(DEFAULT_SETTINGS)


def reset_placement(env, placement, path, seed):
    pose, yaw = placement.start(env.built.vehicle)
    observation, _ = env.reset(
        seed=seed,
        options={"tractor_pose": pose, "trailer_yaw": yaw, "reference_path": path},
    )
    return observation


def open_episode(
    selected,
    side,
    *,
    obstacles=(),
    placement=None,
    path=None,
    noise_std=None,
    observer_gain=0.0,
    seed=SEED,
    yard=None,
    parked_collisions=True,
):
    label, bundle_name = CONTROLLERS[selected]
    scenario = Scenario.load(
        ROOT / f"configs/scenarios/b4_probes/quarter_{side}_v1.yaml"
    )
    if yard is not None:
        built = scenario.build()
        obstacles = (
            yard.obstacles(
                built.vehicle, built.dock, parked_collisions=parked_collisions
            )
            + obstacles
        )
        scenario = replace(
            scenario, name=f"{yard.specification_id}-door-{yard.target_door:02d}"
        )
        if isinstance(yard, CampusServiceCenter):
            scenario = replace(
                scenario,
                task_path=ROOT
                / "configs/environments/service_center_campus_maneuver_v1.yaml",
            )
    scenario = replace(
        scenario,
        obstacles=obstacles,
        randomization=replace(
            scenario.randomization,
            measurement_noise=noise_std,
            measurement_filter_gain=observer_gain if noise_std is not None else 0.0,
        ),
    )
    bundle = None
    if bundle_name is not None:
        bundle = load_bundle(ROOT / "models" / f"{bundle_name}.dockpolicy.zip")
        scenario = replace(scenario, action_mode=bundle.scenario.action_mode)
    env = ScenarioDockingEnv(scenario, backend="3d")
    if placement is None or path is None:
        episode = resolve_episode(scenario, seed)
        observation, _ = env.reset(options={"resolved_episode": episode})
    else:
        observation = reset_placement(env, placement, path, seed)
    if bundle is None:
        config = ControllerConfigurations.load(
            ROOT / "configs/controllers/maneuver_controllers_v1.yaml"
        ).nmpc
        controller = nmpc_controller_factory(config)(env)
    else:
        controller = PPOController(
            bundle.load_policy(), action_size=env.action_space.shape[0]
        )
    controller.reset()
    return label, env, observation, controller


def speed_plot(limits):
    figure = mujoco.MjvFigure()
    figure.title = "Speed (m/s)"
    figure.xlabel = "Time from now (s)"
    figure.linename[:2] = [b"Speed target", b"Simulated speed"]
    figure.linergb[:2] = [(1.0, 0.74, 0.28), (0.36, 0.85, 1.0)]
    figure.range[:] = (
        (-SPEED_HISTORY_SECONDS, 0.0),
        (-1.15 * limits.reverse_speed_abs_max, 1.15 * limits.forward_speed_max),
    )
    figure.flg_extend = 0
    return figure


def update_speed_plot(figure, history):
    count = len(history)
    figure.linepnt[:2] = count
    if count:
        times, commanded, actual = zip(*history, strict=True)
        figure.linedata[:2, : 2 * count : 2] = [t - times[-1] for t in times]
        figure.linedata[0, 1 : 2 * count : 2] = commanded
        figure.linedata[1, 1 : 2 * count : 2] = actual


def tracking_plots():
    figures = []
    for index, (title, _) in enumerate(TRACKING_PLOTS):
        figure = mujoco.MjvFigure()
        figure.title = title
        figure.xlabel = "Distance (m)"
        figure.linename[:2] = [b"True error", b"Controller estimate"]
        figure.linergb[:3] = [(0.36, 0.85, 1.0), (1.0, 0.74, 0.28), (0.5, 0.5, 0.5)]
        figure.flg_legend = int(index == 0)
        figure.flg_extend = 0
        figures.append(figure)
    return figures


def tracking_errors(tracking):
    return (
        degrees(tracking.tractor_heading_error),
        degrees(tracking.trailer_heading_error),
        tracking.lateral_error,
    )


def tracking_sample(task, distance):
    return (
        distance,
        tracking_errors(task.tracking),
        tracking_errors(task.measured_tracking),
    )


def update_tracking_plots(figures, history, noisy):
    count = min(len(history), mujoco.mjMAXLINEPNT)
    end = max(1.0, history[-1][0]) if history else 1.0
    if count:
        distances, actual, measured = zip(*history, strict=True)
        sample = np.linspace(0, len(history) - 1, count, dtype=int)
        x = np.asarray(distances)[sample]
        values = np.stack((actual, measured) if noisy else (actual,))
        peaks = np.max(np.abs(values), axis=(0, 1))
    for metric, (figure, (_, minimum)) in enumerate(
        zip(figures, TRACKING_PLOTS, strict=True)
    ):
        limit = max(minimum, float(peaks[metric]) * 1.10) if count else minimum
        figure.range[:] = ((0.0, end), (-limit, limit))
        figure.linename[1] = b"Controller estimate" if noisy else b""
        figure.linepnt[:3] = (count, count if noisy else 0, 2)
        figure.linedata[2, :4] = (0.0, 0.0, end, 0.0)
        if count:
            rows = len(values)
            figure.linedata[:rows, : 2 * count : 2] = x
            figure.linedata[:rows, 1 : 2 * count : 2] = values[:, sample, metric]


def draw_telemetry(viewer, figures):
    viewport = viewer.viewport
    if viewport is None or viewport.width <= 0 or viewport.height <= 0:
        return
    width = round(viewport.width * 0.34) // 2
    height = round(viewport.height * 0.36) // 2
    if not width or not height:
        return
    left = viewport.left + viewport.width - min(2, len(figures)) * width
    top = viewport.bottom + viewport.height
    viewer.set_figures(
        [
            (
                mujoco.MjrRect(
                    left + (index % 2) * width,
                    top - (index // 2 + 1) * height,
                    width,
                    height,
                ),
                figure,
            )
            for index, figure in enumerate(figures)
        ]
    )


def sensor_noise(position, angle):
    angle = radians(angle)
    return (position, angle, angle) if position or angle else None


def open_noise_panel(values, updates, route_keys=None):
    options = ["--route-setup"] if route_keys is not None else []
    panel = Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("mujoco_noise_controls.py")),
            *(str(value) for value in values),
            *options,
        ],
        stdin=PIPE,
        stdout=PIPE,
        text=True,
    )

    def read_updates():
        with panel.stdout as output:
            for message in output:
                try:
                    payload = json.loads(message)
                    if route_keys is not None and payload == {"open_route_setup": True}:
                        route_keys.put(ord("."))
                        continue
                    position, angle = payload
                    updates.put((parse_deviation(position), parse_deviation(angle)))
                except (TypeError, ValueError, argparse.ArgumentTypeError) as error:
                    print(f"Noise panel update rejected: {error}", file=sys.stderr)

    Thread(target=read_updates, daemon=True).start()
    return panel


def send_panel(panel, message):
    if panel is not None and panel.poll() is None:
        try:
            panel.stdin.write(message + "\n")
            panel.stdin.flush()
            return True
        except BrokenPipeError:
            pass
    return False


def raise_panel(panel):
    return send_panel(panel, "show")


def show_noise_panel(panel, values, updates, route_keys=None):
    return (
        panel if raise_panel(panel) else open_noise_panel(values, updates, route_keys)
    )


def yard_setup_state(yard, placement):
    site = placement.at_site(yard)
    return {
        "door": yard.target_door,
        "pose": [site.tail.x, site.tail.y, degrees(site.yaw), degrees(site.hitch)],
    }


def open_yard_setup(yard, placement, updates):
    settings = {
        **yard_setup_state(yard, placement),
        "viewer_pid": os.getpid(),
        "doors": [n for n in range(1, yard.doors + 1) if n not in yard.occupied_doors],
        "bounds": [
            -yard.yard_depth - yard.terminal_depth,
            yard.yard_depth,
            -yard.yard_width / 2,
            yard.yard_width / 2,
        ],
    }
    panel = Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("mujoco_yard_controls.py")),
            json.dumps(settings),
        ],
        stdin=PIPE,
        stdout=PIPE,
        text=True,
    )

    def read_setup():
        with panel.stdout as output:
            for line in output:
                updates.put(json.loads(line))

    Thread(target=read_setup, daemon=True).start()
    return panel


def noise_readout(randomization):
    noise = randomization.measurement_noise
    if noise is None:
        return "Exact state | Noise off"
    return (
        f"Position SD {noise[0]:.3g} m | Heading/hitch SD {degrees(noise[1]):.3g} deg\n"
        f"Observer gain {randomization.measurement_filter_gain:g}"
    )


def main():
    with NOISE_STUDY.open() as source:
        noise_conditions = yaml.safe_load(source)["conditions"]
    levels = [(0.0, 0.0)] + [
        (position, heading)
        for position, heading, _ in noise_conditions["measurement_noise"].values()
    ]
    observer_gain = noise_conditions["measurement_filter_gain"]["filtered"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--place", action="store_true", help="open in placement mode")
    parser.add_argument(
        "--obstacles",
        action="store_true",
        help="open in placement mode with the saved two-obstacle detour layout",
    )
    parser.add_argument(
        "--noise-level", type=int, choices=range(len(levels)), help="study preset"
    )
    parser.add_argument(
        "--noise-position-m", type=parse_deviation, help="position SD on each axis in m"
    )
    parser.add_argument(
        "--noise-angle-deg",
        type=parse_deviation,
        help="heading and hitch-angle SD in deg",
    )
    parser.add_argument(
        "--no-noise-panel",
        action="store_true",
        help="use only viewer keyboard controls",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="repeatable episode seed"
    )
    parser.add_argument(
        "--no-tracking-plots", action="store_true", help="show the speed chart only"
    )
    parser.add_argument(
        "--service-center", action="store_true", help="load the LTL yard"
    )
    parser.add_argument(
        "--demo", action="store_true", help="plan the seeded LTL demo on startup"
    )
    parser.add_argument("--dock-door", type=int, help="assign a free numbered door")
    parser.add_argument(
        "--small-yard", action="store_true", help="load the original 12-door terminal"
    )
    parser.add_argument(
        "--start-tail",
        nargs=4,
        type=float,
        metavar=("X", "Y", "YAW_DEG", "HITCH_DEG"),
        help="start pose in site coordinates for the 40-door terminal",
    )
    parser.add_argument(
        "--visual-only-trailers",
        action="store_true",
        help="exclude parked trailers from collision and planning",
    )
    parser.add_argument(
        "--hide-route", action="store_true", help="hide the route overlay"
    )
    parser.add_argument(
        "--camera",
        choices=(
            "terminal_aerial",
            "dock_approach",
            "terminal_overhead",
            "door_side",
            "follow",
        ),
        default="terminal_aerial",
        help="initial service-center camera",
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    yard = None
    if (
        args.service_center
        or args.demo
        or args.small_yard
        or args.dock_door is not None
    ):
        small = args.small_yard or (
            args.demo and not args.service_center and args.dock_door is None
        )
        try:
            if small:
                yard = ServiceCenter.load(
                    ROOT / "configs/environments/ltl_service_center_v1.yaml",
                    args.dock_door,
                )
            else:
                yard = CampusServiceCenter.load(
                    ROOT / "configs/environments/ltl_service_center_40_v1.yaml",
                    args.dock_door,
                )
        except (TypeError, ValueError) as error:
            parser.error(str(error))
    campus = isinstance(yard, CampusServiceCenter)
    display_yard = yard
    if args.start_tail is not None and (
        not campus or not all(map(isfinite, args.start_tail))
    ):
        parser.error(
            "--start-tail requires the 40-door terminal and four finite values"
        )
    if args.visual_only_trailers and yard is None:
        parser.error("--visual-only-trailers requires the service-center scene")
    parked_collisions = not args.visual_only_trailers
    route_visible = not args.hide_route
    plots_visible = True
    camera = args.camera
    custom_noise = args.noise_position_m is not None or args.noise_angle_deg is not None
    if custom_noise and args.noise_level is not None:
        parser.error("use --noise-level or the custom noise inputs, not both")
    initial_noise = (
        (args.noise_position_m or 0.0, args.noise_angle_deg or 0.0)
        if custom_noise
        else levels[args.noise_level or 0]
    )
    obstacles = (
        Scenario.load(
            ROOT / "configs/scenarios/b4_probes/planner_detour_v1.yaml"
        ).obstacles
        if args.obstacles
        else ()
    )
    keys = SimpleQueue()
    noise_updates = SimpleQueue()
    yard_updates = SimpleQueue()
    panel = None
    yard_panel = None
    selected, side = "2", SIDES[0]
    active_noise = next_noise = initial_noise
    label, env, observation, controller = open_episode(
        selected,
        side,
        obstacles=obstacles,
        noise_std=sensor_noise(*active_noise),
        observer_gain=observer_gain,
        seed=args.seed,
        yard=yard,
        parked_collisions=parked_collisions,
    )
    sim = env.task_env.simulator
    xml = ET.fromstring(sim.xml)
    style_truck(xml, env.built.vehicle)
    if campus:
        style_campus(xml, yard, env.built.vehicle, env.built.dock, parked_collisions)
    elif yard is not None:
        style_service_center(
            xml, yard, env.built.vehicle, env.built.dock, parked_collisions
        )
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    check_model(sim.model, model, env.built.obstacles)
    data = mujoco.MjData(model)
    placement = (
        Placement.from_state(env) if args.place or args.obstacles or yard else None
    )
    if args.demo:
        x, y, yaw, hitch = yard.demo_start
        placement = Placement(Point2D(x, y), radians(yaw), radians(hitch))
    if args.start_tail is not None:
        x, y, yaw, hitch = args.start_tail
        try:
            placement = Placement(Point2D(x, y), radians(yaw), radians(hitch)).at_door(
                yard
            )
            placement_state(env.built, placement, yard)
        except ValueError as error:
            parser.error(str(error))
    plan = None
    pending = None
    planning = ThreadPoolExecutor(max_workers=1)
    stop_planning = Event()
    controller_period = env.built.vehicle.timing.controller_period
    history = deque(maxlen=ceil(SPEED_HISTORY_SECONDS / controller_period) + 1)
    speed_figure = speed_plot(env.built.vehicle.limits)
    error_figures = [] if args.no_tracking_plots else tracking_plots()
    tracking_history = [tracking_sample(env.task_env, 0.0)] if error_figures else []
    last_tail = env.built.vehicle.trailer.rear_face(env.state.trailer_pose)
    command = None

    def local_obstacles(target_yard):
        if campus:
            return tuple(
                target_yard.reframe_obstacle(box, display_yard) for box in obstacles
            )
        return obstacles

    def campus_plan_inputs(built, target_yard):
        obstacles = target_yard.obstacles(
            built.vehicle, built.dock, parked_collisions=parked_collisions
        )
        return replace(built, obstacles=obstacles + local_obstacles(target_yard))

    def display_point(point):
        return display_yard.to_dock(yard.to_site(point)) if campus else point

    def display_yaw():
        return yard.frame_yaw - display_yard.frame_yaw if campus else 0.0

    def mark_door(door, assigned):
        color = yard.palette["green" if assigned else "yellow"]
        for side in (-1, 1):
            model.geom(f"door_{door:02d}_stripe_{side}").rgba[:] = np.fromstring(
                color, sep=" "
            )
        light = yard.palette["green"] if assigned else "0.24 0.27 0.27 1"
        model.geom(f"door_{door:02d}_light").rgba[:] = np.fromstring(light, sep=" ")
        ground_prefix = f"door_{door:02d}_ground_"
        ground = np.fromstring(yard.palette["green" if assigned else "white"], sep=" ")
        for index in range(model.ngeom):
            geom = model.geom(index)
            if geom.name.startswith(ground_prefix):
                geom.rgba[:] = ground

    def report_noise():
        readout = noise_readout(env.scenario.randomization).replace("\n", " | ")
        print(f"{label} | {readout} | Seed {args.seed}", flush=True)

    def sync_noise_controls():
        position, angle = next_noise
        readout = f"{position:g} m position / {angle:g}° heading and hitch"
        status = (
            f"Active for this run: {readout}."
            if active_noise == next_noise
            else f"Queued: {readout}. Press R to reset or start a fresh run."
        )
        send_panel(panel, json.dumps({"status": status}))

    def restart_episode():
        nonlocal label, env, observation, controller, active_noise, command
        nonlocal last_tail
        previous_env = env
        label, env, observation, controller = open_episode(
            selected,
            side,
            obstacles=local_obstacles(yard),
            placement=placement,
            path=None if plan is None else plan.path,
            noise_std=sensor_noise(*next_noise),
            observer_gain=observer_gain,
            seed=args.seed,
            yard=yard,
            parked_collisions=parked_collisions,
        )
        previous_env.close()
        active_noise = next_noise
        command = None
        history.clear()
        if error_figures:
            tracking_history[:] = [tracking_sample(env.task_env, 0.0)]
            last_tail = env.built.vehicle.trailer.rear_face(env.state.trailer_pose)
        report_noise()
        sync_noise_controls()

    def update_visual_state():
        source = env.task_env.simulator.data
        data.qpos[:] = source.qpos
        data.qvel[:] = source.qvel
        data.time = source.time
        if placement is not None and plan is None:
            pose, yaw = placement.start(env.built.vehicle)
            data.joint("tractor_free").qpos[:] = (
                pose.x,
                pose.y,
                0.0,
                cos(pose.yaw / 2),
                0.0,
                0.0,
                sin(pose.yaw / 2),
            )
            data.joint("hitch_yaw").qpos[0] = wrap_angle(yaw - pose.yaw)
            data.qvel[:] = 0.0
            data.time = 0.0
        if campus and yard.target_door != display_yard.target_door:
            free = data.joint("tractor_free").qpos
            point = display_point(Point2D(free[0], free[1]))
            free[:2] = point.x, point.y
            angle = display_yaw()
            if angle:
                rotation = np.array([cos(angle / 2), 0, 0, sin(angle / 2)])
                orientation = np.empty(4)
                mujoco.mju_mulQuat(orientation, rotation, free[3:7])
                free[3:7] = orientation
        mujoco.mj_forward(model, data)

    update_visual_state()
    running = ended = False
    status = "Place the rig, then press P" if placement else "Paused"

    def current_placement():
        if placement is not None and (plan is None or env.state.simulation_time == 0):
            return placement
        return Placement.from_state(env)

    def sync_yard_controls(*, report_status=False):
        if yard_panel is None:
            return
        payload = yard_setup_state(yard, current_placement())
        if report_status:
            payload["status"] = status
        send_panel(yard_panel, json.dumps(payload))

    def show_yard_controls():
        nonlocal yard_panel, status
        try:
            if not raise_panel(yard_panel):
                yard_panel = open_yard_setup(yard, current_placement(), yard_updates)
            sync_yard_controls()
            print("Showing Service Center Route Setup.", flush=True)
        except OSError as error:
            status = f"Route setup unavailable | {error}"
            print(status, file=sys.stderr, flush=True)

    try:
        with mujoco.viewer.launch_passive(
            model,
            data,
            key_callback=keys.put,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            print(
                "Live MuJoCo quarter arc ready. 1: Policy 1, 2: Policy 2, "
                "3: NMPC, 4: B4, Enter: run/pause, R: reset, M: mirror, "
                "E: place rig, P: plan, Up/Left/Right/PgDn: move, 6/7: yaw, "
                "8/9: hitch, Down: toggle plots, Esc: close.",
                flush=True,
            )
            report_noise()
            if yard is not None:
                print(
                    f"LTL yard | Door {yard.target_door:02d} | "
                    f"{model.ngeom} render geoms | F9 camera, F10 route visibility",
                    flush=True,
                )
            if not args.no_noise_panel:
                try:
                    panel = open_noise_panel(
                        next_noise, noise_updates, keys if campus else None
                    )
                    sync_noise_controls()
                except OSError as error:
                    print(f"Noise panel unavailable: {error}", file=sys.stderr)
            if campus and not args.demo and args.start_tail is None:
                show_yard_controls()

            follow_anchor = None

            def rig_in_display():
                return display_point(current_placement().tail)

            def frame_camera():
                nonlocal follow_anchor
                follow_anchor = None
                if yard is not None and camera != "follow":
                    target, distance, azimuth, elevation = yard.cameras()[camera]
                elif yard is not None:
                    rig = current_placement().tail
                    follow_anchor = rig_in_display()
                    target, distance, azimuth, elevation = (
                        (rig.x, rig.y, 1.2),
                        33,
                        132,
                        -39,
                    )
                else:
                    if placement is None:
                        target = (
                            26,
                            9 if side == "positive" else -9,
                            0.6,
                        )
                        distance = 62
                    else:
                        x, y = placement.tail.x, placement.tail.y
                        target = (x / 2, y / 2, 0.6)
                        distance = max(62, 1.5 * hypot(x, y))
                    azimuth, elevation = 112, -52
                if campus:
                    point = display_point(Point2D(target[0], target[1]))
                    target = point.x, point.y, target[2]
                    azimuth += degrees(display_yaw())
                viewer.cam.lookat[:] = target
                viewer.cam.distance = distance
                viewer.cam.azimuth, viewer.cam.elevation = azimuth, elevation
                viewer.cam.orthographic = int(
                    yard is not None and camera == "terminal_overhead"
                )

            def frame_route():
                with viewer.lock():
                    route = (
                        env.reference_path.points
                        if placement is None
                        else ()
                        if plan is None
                        else plan.path.points
                    )
                    if campus:
                        route = tuple(display_point(point) for point in route)
                    draw_route_3d(viewer, route if route_visible else ())

            with viewer.lock():
                frame_camera()
            frame_route()

            def start_planning(built):
                nonlocal pending, plan, running, ended, status
                plan = None
                running = ended = False
                status = "Hybrid A* planning..."
                pending = planning.submit(
                    plan_placement,
                    built,
                    placement,
                    yard,
                    should_cancel=stop_planning.is_set,
                )
                frame_route()

            if args.demo:
                keys.put(ord("P"))

            def accept_noise(values):
                nonlocal next_noise
                next_noise = values
                ready = pending is None and (placement is None or plan is not None)
                if (
                    ready
                    and next_noise != active_noise
                    and not running
                    and not ended
                    and env.task_env.episode_steps == 0
                ):
                    restart_episode()
                else:
                    sync_noise_controls()

            next_pose_sync = 0.0
            while viewer.is_running():
                start = monotonic()
                if not noise_updates.empty():
                    values = noise_updates.get_nowait()
                    while not noise_updates.empty():
                        values = noise_updates.get_nowait()
                    accept_noise(values)
                if pending is not None and pending.done():
                    try:
                        plan = pending.result()
                        restart_episode()
                        status = "Route ready | Enter to run"
                    except ValueError as error:
                        plan = None
                        status = f"No route | {error}"
                    print(status, flush=True)
                    pending = None
                    frame_route()
                    sync_yard_controls(report_status=True)
                if pending is None and not yard_updates.empty():
                    request = yard_updates.get_nowait()
                    while not yard_updates.empty():
                        request = yard_updates.get_nowait()
                    try:
                        next_yard = replace(yard, target_door=request["door"])
                        site_pose = current_placement().at_site(yard)
                        if request["pose"] is not None:
                            x, y, yaw, hitch = request["pose"]
                            site_pose = Placement(
                                Point2D(x, y), radians(yaw), radians(hitch)
                            )
                        user_pose = site_pose.at_door(next_yard)
                        built = campus_plan_inputs(env.built, next_yard)
                    except ValueError as error:
                        print(f"Route setup rejected | {error}", flush=True)
                        status = f"Route setup rejected | {error}"
                    else:
                        with viewer.lock():
                            mark_door(yard.target_door, False)
                            mark_door(next_yard.target_door, True)
                        yard, placement, plan = next_yard, user_pose, None
                        start_planning(built)
                    sync_yard_controls(report_status=True)
                while not keys.empty():
                    key = keys.get_nowait()
                    choice = chr(key) if 0 <= key < 128 else ""
                    if key == ESCAPE:
                        return
                    if key == DOWN_ARROW:
                        plots_visible = not plots_visible
                        if not plots_visible:
                            viewer.clear_figures()
                    elif campus and (key == 297 or choice == "."):  # GLFW F8
                        show_yard_controls()
                    elif key == 298 and yard is not None:  # GLFW F9
                        cameras = (*yard.cameras(), "follow")
                        camera = cameras[(cameras.index(camera) + 1) % len(cameras)]
                        with viewer.lock():
                            frame_camera()
                    elif key == 299:  # GLFW F10
                        route_visible = not route_visible
                        frame_route()
                    elif choice in ("[", "]", "-", "="):
                        position, angle = next_noise
                        if choice in ("[", "]"):
                            change = 0.05 if choice == "]" else -0.05
                            position = max(0.0, round(position + change, 12))
                        else:
                            change = 0.25 if choice == "=" else -0.25
                            angle = max(0.0, round(angle + change, 12))
                        accept_noise((position, angle))
                    elif choice == "N":
                        try:
                            panel = show_noise_panel(
                                panel,
                                next_noise,
                                noise_updates,
                                keys if campus else None,
                            )
                            sync_noise_controls()
                            print("Showing MuJoCo Sensor Noise controls.", flush=True)
                        except OSError as error:
                            print(f"Noise panel unavailable: {error}", file=sys.stderr)
                    elif pending is not None:
                        continue
                    elif choice == "E":
                        if placement is None or plan is not None:
                            placement = Placement.from_state(env)
                        plan = None
                        running = ended = False
                        status = "Place the rig, then press P"
                        frame_route()
                        sync_yard_controls()
                    elif placement is not None and (
                        key in TRANSLATION_KEYS or choice in ROTATIONS
                    ):
                        limit = env.built.vehicle.limits.articulation_soft_abs_max
                        pose = current_placement()
                        if campus:
                            pose = pose.at_site(yard).adjusted(key, choice, limit)
                            placement = pose.at_door(yard)
                        else:
                            placement = pose.adjusted(key, choice, limit)
                        plan = None
                        running = ended = False
                        status = "Pose edited | P to plan"
                        frame_route()
                        sync_yard_controls()
                    elif choice == "P" and placement is not None:
                        built = env.built
                        if campus:
                            built = campus_plan_inputs(built, yard)
                        start_planning(built)
                        sync_yard_controls(report_status=True)
                    elif choice in CONTROLLERS or choice in ("R", "M"):
                        if choice in CONTROLLERS:
                            selected = choice
                        if choice == "M":
                            side = SIDES[1] if side == SIDES[0] else SIDES[0]
                            placement = plan = None
                        restart_episode()
                        running = ended = False
                        status = (
                            "Place the rig, then press P"
                            if placement is not None and plan is None
                            else "Paused"
                        )
                        frame_route()
                        sync_yard_controls()
                    if key in (257, 335):
                        if placement is not None and plan is None:
                            status = "Press P to plan from this pose"
                        else:
                            if ended or (
                                env.task_env.episode_steps == 0
                                and next_noise != active_noise
                            ):
                                restart_episode()
                                ended = False
                            running = not running
                            status = "Running" if running else "Paused"
                if running:
                    task = env.task_env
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
                    command = info["requested_command"]
                    state = env.state
                    if error_figures:
                        tail = env.built.vehicle.trailer.rear_face(state.trailer_pose)
                        distance = tracking_history[-1][0] + hypot(
                            tail.x - last_tail.x, tail.y - last_tail.y
                        )
                        tracking_history.append(tracking_sample(task, distance))
                        last_tail = tail
                    history.append(
                        (
                            state.simulation_time,
                            command["target_speed"],
                            state.longitudinal_speed,
                        )
                    )
                    if terminated or truncated:
                        status = (
                            str(info["termination_reason"]).replace("_", " ").title()
                        )
                        if info["is_success"]:
                            status = "Docked"
                        elif info.get("stalled"):
                            status = "Stalled"
                        ended, running = True, False
                    if start >= next_pose_sync or ended:
                        sync_yard_controls()
                        next_pose_sync = start + 0.2
                with viewer.lock():
                    # The native viewer also uses digits to toggle geom groups.
                    viewer.opt.geomgroup[0], viewer.opt.geomgroup[3] = 1, 0
                    update_visual_state()
                    if follow_anchor is not None:
                        anchor = rig_in_display()
                        viewer.cam.lookat[:2] += (
                            anchor.x - follow_anchor.x,
                            anchor.y - follow_anchor.y,
                        )
                        follow_anchor = anchor
                mode = "Original 90 deg" if side == "positive" else "Mirrored 90 deg"
                detail = "E place rig | M switch fixed side"
                if placement is not None:
                    mode = "Hybrid A* | Placed start"
                    shown = placement.at_site(yard) if campus else placement
                    frame_label = "Site tail" if campus else "Tail"
                    detail = (
                        f"{frame_label} ({shown.tail.x:.1f}, {shown.tail.y:.1f}) m | "
                        f"yaw {degrees(shown.yaw):+.0f} deg | "
                        f"hitch {degrees(shown.hitch):+.0f} deg\n"
                        "Up/Left/Right/PgDn move | 6/7 yaw | 8/9 hitch | P plan"
                    )
                    if plan is not None:
                        detail += (
                            f"\nRoute: {plan.reverse_length:.1f} m reverse, "
                            f"{plan.forward_length:.1f} m forward"
                        )
                        if selected == "1" and plan.forward_length > 0:
                            detail += "\nPolicy 1 cannot command the forward segments."
                editing = placement is not None and plan is None
                elapsed = 0.0 if editing else env.state.simulation_time
                noise_label = noise_readout(env.scenario.randomization)
                if yard is not None:
                    mode = (
                        f"Door {yard.target_door:02d} | {len(yard.occupied_doors)}/"
                        f"{yard.doors} occupied | {mode}"
                    )
                    detail += f"\nF9 camera | F10 route | {camera.replace('_', ' ')}"
                    if campus:
                        detail += "\nF8 or . choose door and start pose"
                if next_noise != active_noise:
                    position, angle = next_noise
                    noise_label += f"\nNext run SD {position:.3g} m / {angle:.3g} deg"
                vehicle = env.built.vehicle
                reverse_target = (
                    vehicle.command.nominal_target_speed
                    if env.scenario.action_mode == "fixed_reverse"
                    else -vehicle.limits.reverse_speed_abs_max
                )
                reverse_label = (
                    "Fixed reverse target"
                    if selected == "1"
                    else "Reverse target limit"
                )
                telemetry = "Commands appear when the run starts."
                if not editing and command is not None:
                    steering_rate = degrees(command["steering_rate"])
                    telemetry = (
                        f"Speed target {command['target_speed']:+.2f} | "
                        f"simulated {env.state.longitudinal_speed:+.2f} m/s\n"
                        f"Steering rate cmd {steering_rate:+.1f} deg/s"
                    )
                    tracking = env.task_env.tracking
                    if tracking.distance_to_cusp is not None:
                        direction = "Forward" if tracking.direction > 0 else "Reverse"
                        telemetry += (
                            f"\n{direction} leg | {tracking.distance_to_cusp:.2f} m "
                            "to direction change"
                        )
                viewer.set_texts(
                    [
                        (
                            100,
                            mujoco.mjtGridPos.mjGRID_TOPLEFT,
                            f"{label}\n{status} | {elapsed:.1f} s simulated\n"
                            f"{noise_label}\n"
                            f"{reverse_label} {reverse_target:+.2f} m/s\n"
                            f"{telemetry}",
                            None,
                        ),
                        (
                            100,
                            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                            f"{mode} | {PLAYBACK:g}x | Seed {args.seed}\n"
                            "1 Fixed | 2 Learned | 3 NMPC | 4 B4\n"
                            "Enter run/pause | R reset | M mirror | Esc close\n"
                            "N noise panel | [ / ] position | - / = angle\n"
                            f"Down {'hide' if plots_visible else 'show'} plots\n"
                            f"{detail}",
                            None,
                        ),
                    ]
                )
                if plots_visible:
                    update_speed_plot(speed_figure, () if editing else history)
                    if error_figures:
                        update_tracking_plots(
                            error_figures,
                            () if editing else tracking_history,
                            noisy=env.scenario.randomization.measurement_noise
                            is not None,
                        )
                    draw_telemetry(viewer, [speed_figure, *error_figures])
                viewer.sync()
                dt = controller_period / PLAYBACK
                sleep(max(0.0, dt - (monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        stop_planning.set()
        for control in (yard_panel, panel):
            if control is not None and control.poll() is None:
                control.terminate()
                try:
                    control.wait(timeout=1)
                except TimeoutExpired:
                    control.kill()
                    control.wait()
        planning.shutdown(wait=False, cancel_futures=True)
        env.close()


if __name__ == "__main__":
    main()
