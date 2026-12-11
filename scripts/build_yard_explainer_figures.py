"""Draw the shared yard and an NMPC prediction from the frozen detour case."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from trailer_docking.controllers.base import ControllerContext
from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.controllers.nmpc import make_docking_controller
from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.state import Point2D, Pose2D
from trailer_docking.evaluation.episodes import ResolvedEpisode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.training.methods import nmpc_controller_factory
from trailer_docking.visualization.topdown import (
    SERVICE_DOCK_X,
    SERVICE_YARD_LENGTH,
    SERVICE_YARD_WIDTH,
    TopDownView,
)

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "results/20261209-1636_submission_gymnasium-replays/resolved_cases.yaml"
FIGURES = ROOT / "reports/presentation/figures"


def scene(env):
    view = TopDownView(env.built.vehicle, env.built.dock, title=" ")
    view.set_route(env.reference_path.points)
    view.set_obstacles(env.built.obstacles)
    view.update(env.state)
    axes = view.axes
    axes.get_legend().remove()
    for label in axes.texts:
        label.set_clip_on(True)
        if label.get_text().startswith("t ="):
            label.set_visible(False)
    axes.set_xlabel("Along building (m)")
    axes.set_ylabel("Out from building (m)")
    view.figure.set_size_inches(10.4, 5.7)
    return view


def save(view, name):
    from matplotlib import pyplot as plt

    for suffix in ("png", "svg"):
        view.figure.savefig(FIGURES / f"{name}.{suffix}", dpi=190, bbox_inches="tight")
    plt.close(view.figure)


def overview(env):
    view = scene(env)
    view.set_view_bounds(
        Bounds1D(-7, SERVICE_YARD_WIDTH + 4),
        Bounds1D(SERVICE_DOCK_X - SERVICE_YARD_LENGTH - 4, SERVICE_DOCK_X + 4),
    )
    axes = view.axes
    axes.set_title("Full-size service-center yard", loc="left", fontweight="bold")
    axes.axhline(SERVICE_YARD_WIDTH, color="#95a6a3", lw=1)
    axes.text(101, 84, "100 m deep", color="#435950", ha="center", fontsize=11)
    axes.annotate(
        "Active loading bay",
        (SERVICE_DOCK_X, 2),
        (SERVICE_DOCK_X + 26, 13),
        arrowprops={"arrowstyle": "-", "color": "#235a46"},
        color="#235a46",
        fontweight="bold",
    )
    axes.annotate(
        "Detour and start pose",
        (73, 47),
        (16, 64),
        arrowprops={"arrowstyle": "-", "color": "#235a46"},
        color="#235a46",
        fontweight="bold",
    )
    save(view, "yard_environment_overview")


def prediction(env, observation, configuration):
    controller = make_docking_controller(env, configuration)
    controller.act(
        ControllerContext(
            observation=observation,
            state=env.task_env.measured_state,
            path=env.reference_path,
            tracking=env.task_env.measured_tracking,
            vehicle=env.built.vehicle,
            step_index=env.task_env.episode_steps,
        )
    )
    states = controller.predicted_states
    if not controller.last_solve_succeeded or states is None:
        raise RuntimeError("the recorded start did not yield an NMPC prediction")
    vehicle = env.built.vehicle
    tractor, trailer = vehicle.tractor, vehicle.trailer
    view = scene(env)
    view.set_view_bounds(Bounds1D(-6, 67), Bounds1D(-13, 49))
    positions = []
    for x, y, tractor_yaw, trailer_yaw, *_ in states.T:
        hitch = tractor.hitch(Pose2D(x, y, tractor_yaw))
        pose = vehicle.geometry.trailer_pose_from_hitch(hitch, trailer_yaw)
        positions.append(view.display_xy(trailer.rear_face(pose)))
    xy = np.asarray(positions)
    axes = view.axes
    axes.set_title(
        "One NMPC solve at the start of the detour", loc="left", fontweight="bold"
    )
    axes.plot(
        *xy.T, color="#193d78", lw=3, zorder=8, label="Predicted trailer-tail motion"
    )
    axes.scatter(*xy[::10].T, color="#193d78", s=20, zorder=9)
    axes.scatter(*xy[0], facecolor="white", edgecolor="#193d78", s=42, zorder=10)
    axes.annotate(
        "Current tail",
        xy[0],
        (xy[0, 0] - 12, xy[0, 1] - 14),
        arrowprops={"arrowstyle": "-", "color": "#193d78"},
        color="#193d78",
    )
    seconds = configuration.horizon_steps * vehicle.timing.controller_period
    axes.annotate(
        f"{seconds:g} s prediction",
        xy[-1],
        (xy[-1, 0] + 10, xy[-1, 1] + 4),
        arrowprops={"arrowstyle": "-", "color": "#193d78"},
        color="#193d78",
    )
    axes.plot([], [], color="#1a9c3c", ls="--", lw=2, label="Reference route")
    axes.legend(
        handles=axes.get_lines()[-2:],
        loc="lower left",
        fontsize=10,
        framealpha=0.96,
    )
    save(view, "yard_nmpc_prediction")


def dock_closeup(case, scenario, episode):
    states = []
    policy = load_bundle(ROOT / "models/ladder_b3_obstacle_training.dockpolicy.zip")
    (result,) = run_docking_test(
        scenario,
        policy.load_policy(),
        backend="2d",
        max_episode_steps=case["max_episode_steps"],
        resolved_episodes=(episode,),
        on_state=states.append,
    )
    if not result.success:
        raise RuntimeError(
            f"detour did not reproduce the successful dock: {result.outcome}"
        )
    built = scenario.build()
    view = TopDownView(built.vehicle, built.dock, title="Tractor-trailer close-up")
    view.set_route(episode.reference_path.points)
    view.set_obstacles(built.obstacles)
    for index in sorted({*range(0, len(states), 10), len(states) - 1}):
        view.update(states[index])
    final = states[-1]
    tractor, trailer = final.tractor_pose, final.trailer_pose
    x, y = view.display_xy(
        Point2D((tractor.x + trailer.x) / 2, (tractor.y + trailer.y) / 2)
    )
    span = (
        built.vehicle.trailer.hitch_to_axle + built.vehicle.tractor.footprint_x.maximum
    )
    view.axes.set_xlim(x - span, x + span)
    view.axes.set_ylim(y - 0.72 * span, y + 0.72 * span)
    for label in view.axes.texts:
        label.set_clip_on(True)
    view.figure.set_size_inches(11, 8)
    save(view, "yard_gymnasium_dock_closeup")
    print(f"Docked at {final.simulation_time:.1f} s, seed {episode.seed}.")


def environment_closeup(scenario):
    built = scenario.build()
    view = TopDownView(
        built.vehicle,
        built.dock,
        title="Gymnasium 2D · Loading bay and obstacles",
    )
    view.set_obstacles(built.obstacles)
    view.set_view_bounds(Bounds1D(-5, 33), Bounds1D(-17, 17))
    axes = view.axes
    axes.get_legend().remove()
    axes.set_xlabel("Along service-center building (m)")
    axes.set_ylabel("Out from building (m)")
    for label in axes.texts:
        label.set_clip_on(True)

    target = view.display_xy(built.dock.geometry.target_position)
    axes.annotate(
        "Docking target",
        target,
        (87, 5),
        color="#205a48",
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": "#205a48"},
    )
    bay = built.dock.geometry
    axes.annotate(
        "Active loading bay\n"
        f"{bay.interior_width:g} m wide, {bay.interior_depth:g} m deep",
        (100, 11),
        (89, 15),
        color="#205a48",
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": "#205a48"},
    )
    obstacle = built.obstacles[0]
    axes.annotate(
        "Static obstacles",
        view.display_xy(Point2D(obstacle.x, obstacle.y)),
        (103, 26),
        color="#713609",
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": "#713609"},
    )
    view.figure.set_size_inches(9, 8)
    save(view, "yard_gymnasium_environment_closeup")


def reverse_nmpc(case, scenario, episode):
    """Plot successive rig poses from the frozen offset reverse-only episode."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    states = []
    configuration = ControllerConfigurations.load(ROOT / case["nmpc_config"]).nmpc
    (result,) = run_docking_test(
        scenario,
        None,
        controller_factory=nmpc_controller_factory(configuration),
        max_episode_steps=case["max_episode_steps"],
        resolved_episodes=(episode,),
        on_state=states.append,
    )
    if not result.success or any(state.longitudinal_speed > 1e-6 for state in states):
        raise RuntimeError("the frozen NMPC case must dock using reverse only")

    built = scenario.build()
    vehicle, dock = built.vehicle, built.dock.geometry
    figure, ax = plt.subplots(figsize=(11.5, 4), layout="constrained")
    ax.add_patch(
        Rectangle(
            (0, -dock.interior_width / 2),
            dock.interior_depth,
            dock.interior_width,
            facecolor="#f4e8a0",
            edgecolor="#a3832e",
            linewidth=1.0,
        )
    )
    route = episode.reference_path.points
    tail = [vehicle.trailer.rear_face(state.trailer_pose) for state in states]
    ax.plot(
        [p.x for p in route],
        [p.y for p in route],
        color="#22654d",
        linestyle="--",
        linewidth=2.3,
        label="Reference route",
        zorder=3,
    )
    ax.plot(
        [p.x for p in tail],
        [p.y for p in tail],
        color="#9d402a",
        linewidth=1.7,
        label="Actual trailer-tail path",
        zorder=4,
    )
    for state, marker, name, position, opacity in (
        (states[0], tail[0], "Offset start", (18, 0.25), 0.40),
        (
            states[len(states) * 2 // 5],
            tail[len(states) * 2 // 5],
            "Steer through the curve",
            (9, 3.7),
            0.68,
        ),
        (states[-1], tail[-1], "Align at the bay", (1.4, 2.8), 0.94),
    ):
        for footprint, color in (
            (vehicle.tractor.footprint(state.tractor_pose), "#245b9f"),
            (vehicle.trailer.footprint(state.trailer_pose), "#aeb7be"),
        ):
            ax.add_patch(
                Polygon(
                    [(p.x, p.y) for p in footprint],
                    closed=True,
                    facecolor=color,
                    edgecolor="#324247",
                    alpha=opacity,
                    zorder=2,
                )
            )
        ax.scatter(marker.x, marker.y, color="#9d402a", s=26, zorder=6)
        ax.annotate(
            name,
            (marker.x, marker.y),
            position,
            fontsize=11,
            color="#243c36",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#516760"},
            zorder=8,
        )
    ax.scatter(
        dock.target_position.x,
        dock.target_position.y,
        marker="x",
        color="#22654d",
        s=100,
        linewidths=2.5,
        zorder=5,
    )
    ax.set(
        xlim=(-0.8, 23.5),
        ylim=(-1.65, 6.1),
        aspect="equal",
        xlabel="Out from dock (m)",
        ylabel="Lateral position (m)",
        title=(
            "NMPC reverse docking · fixed reverse target "
            f"{vehicle.command.nominal_target_speed:.2f} m/s"
        ),
    )
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    for suffix in ("png", "svg"):
        figure.savefig(
            FIGURES / f"compact_nmpc_reverse_maneuver.{suffix}",
            dpi=200,
            bbox_inches="tight",
        )
    plt.close(figure)
    print(f"Reverse-only dock at {result.maneuver_time:.1f} s, seed {episode.seed}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dock-closeup", action="store_true")
    mode.add_argument("--environment-closeup", action="store_true")
    mode.add_argument("--nmpc-reverse", action="store_true")
    args = parser.parse_args()
    case_name = "compact-arc30-original-offset" if args.nmpc_reverse else "yard-detour"
    case = next(
        item for item in yaml.safe_load(CASES.read_text()) if item["case"] == case_name
    )
    scenario = Scenario.from_dict(case["scenario"])
    if args.environment_closeup:
        environment_closeup(scenario)
        return
    episode = ResolvedEpisode.from_dict(case["episode"])
    if args.nmpc_reverse:
        reverse_nmpc(case, scenario, episode)
        return
    if args.dock_closeup:
        dock_closeup(case, scenario, episode)
        return
    configuration = ControllerConfigurations.load(ROOT / case["nmpc_config"]).nmpc
    with ScenarioDockingEnv(scenario, backend="2d") as env:
        observation, _ = env.reset(options={"resolved_episode": episode})
        overview(env)
        prediction(env, observation, configuration)


if __name__ == "__main__":
    main()
