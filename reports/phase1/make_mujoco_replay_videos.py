"""Record Gymnasium or MuJoCo policy replays without the training UI."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from math import degrees
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.state import VehicleState
from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import FRAME_INTERVAL
from trailer_docking.training.evaluate import (
    Policy,
    run_docking_test,
    straight_reverse_policy,
)

BUNDLE = Path(
    "artifacts/20261126-1213_ppo_ppo-ui-run-1-of-1/gentle_curve_100k.dockpolicy.zip"
)
TRANSFER = Path(
    "configs/experiments/20261126-1942_comparison_gentle-curve-ppo-transfer-pilot.yaml"
)
PERTURBED_VIDEO = "ppo_perturbed_gentle_curve_100k.mp4"


def save_report_montage(video_path: Path, output: Path) -> None:
    """Extract the reset, midpoint, and docked poses from the verified clip."""

    import imageio.v2 as imageio

    with imageio.get_reader(video_path) as video:
        frames = [
            Image.fromarray(video.get_data(i))
            for i in (0, 114, video.count_frames() - 1)
        ]
    gap, label_height = 14, 44
    # Apply the same crop to all three frames to retain a fixed camera view.
    cropped = [frame.crop((0, 64, frame.width, frame.height - 35)) for frame in frames]
    width, height = cropped[0].size
    figure = Image.new("RGB", (3 * width + 2 * gap, height + label_height), "white")
    draw = ImageDraw.Draw(figure)
    label_font = ImageFont.load_default(size=28)
    for i, (frame, caption) in enumerate(
        zip(
            cropped,
            ("Start (0.0 s)", "Mid-maneuver (34.2 s)", "Docked (68.8 s)"),
            strict=True,
        )
    ):
        x = i * (width + gap)
        figure.paste(frame, (x, label_height))
        draw.text(
            (x + width / 2, label_height / 2),
            caption,
            font=label_font,
            fill="#142130",
            anchor="mm",
        )
    figure.save(output)


def record(
    path: Path,
    title: str,
    scenario: Scenario,
    policy: Policy,
    episode: ResolvedEpisode,
    max_steps: int | None = 900,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    start = episode.reference_path.points[-1]
    speedup = 3.0
    dt = scenario.build().vehicle.timing.controller_period
    state: VehicleState | None = None
    last_frame: NDArray[np.uint8] | None = None
    heading = ImageFont.load_default(size=22)
    body = ImageFont.load_default(size=16)

    def on_state(value: VehicleState) -> None:
        nonlocal state
        state = value

    def decorate(frame: NDArray[np.uint8], status: str) -> NDArray[np.uint8]:
        assert state is not None
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 62), fill="#142130")
        draw.text((14, 7), title, fill="white", font=heading)
        draw.text(
            (14, 37),
            f"Seed {episode.seed}  |  start y {start.y:+.2f} m"
            f"  |  heading {degrees(episode.trailer_yaw):+.2f} deg  |  3x playback",
            fill="#d8e6f3",
            font=body,
        )
        draw.rectangle(
            (0, image.height - 34, image.width, image.height), fill="#142130"
        )
        draw.text(
            (14, image.height - 27),
            f"{status}  |  sim time {state.simulation_time:.1f} s"
            f"  |  articulation {degrees(state.articulation_angle):+.1f} deg",
            fill="#a8efbb" if status == "Docked" else "#d8e6f3",
            font=body,
        )
        return np.asarray(image)

    with MP4Recorder(path, fps=speedup / (FRAME_INTERVAL * dt)) as recorder:

        def on_frame(frame: NDArray[np.uint8]) -> None:
            nonlocal last_frame
            last_frame = frame
            recorder.append(decorate(frame, "Reversing"))

        (result,) = run_docking_test(
            scenario,
            policy,
            episodes=1,
            seed=episode.seed,
            max_episode_steps=max_steps,
            backend="3d",
            on_state=on_state,
            on_frame=on_frame,
            resolved_episodes=(episode,),
        )
        assert last_frame is not None
        recorder.append(
            decorate(last_frame, "Docked" if result.success else result.outcome)
        )
        recorder.hold_last(2.0)
        print(
            f"{path}: {result.outcome}, {result.steps} steps,"
            f" {recorder.frame_count} frames"
        )


def record_gymnasium(
    path: Path,
    title: str,
    scenario: Scenario,
    policy: Policy,
    episode: ResolvedEpisode,
    max_steps: int | None,
    *,
    landscape: bool = False,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    from trailer_docking.visualization.topdown import TopDownView

    states: list[VehicleState] = []
    (result,) = run_docking_test(
        scenario,
        policy,
        seed=episode.seed,
        max_episode_steps=max_steps,
        backend="2d",
        on_state=states.append,
        resolved_episodes=(episode,),
    )
    built = scenario.build()
    if built.vehicle.trailer.hitch_to_axle != episode.trailer_hitch_to_axle:
        built = replace(
            scenario,
            overrides=replace(
                scenario.overrides, trailer_hitch_to_axle=episode.trailer_hitch_to_axle
            ),
        ).build()
    vehicle, dock = built.vehicle, built.dock
    route = episode.reference_path.points
    if landscape:
        figure = plt.figure(figsize=(14.4, 8.1), dpi=100)
        view = TopDownView(
            vehicle,
            dock,
            axes=figure.add_axes((0.06, 0.12, 0.62, 0.75)),
            title="Tractor-trailer close-up",
            show_overlay=False,
        )
        overview = TopDownView(
            vehicle,
            dock,
            axes=figure.add_axes((0.74, 0.27, 0.23, 0.53)),
            title="Full route",
            show_overlay=False,
        )
        bay = dock.geometry
        target = bay.target_position
        if built.task.full_rig_finish is not None:
            depth = built.task.full_rig_finish.envelope_depth_m
            view.axes.add_patch(
                Rectangle(
                    (0, -bay.interior_width / 2),
                    depth,
                    bay.interior_width,
                    fill=False,
                    edgecolor="#535e6f",
                    linestyle="--",
                    linewidth=1.5,
                    zorder=5,
                )
            )
            view.axes.annotate(
                "Full-rig scoring area",
                (depth / 2, -bay.interior_width / 2),
                (0, -13),
                textcoords="offset points",
                ha="center",
                color="#535e6f",
                fontsize=10,
                annotation_clip=True,
            )
        for panel in (view, overview):
            panel.axes.set_xlabel("Dock frame x [m]")
            panel.axes.set_ylabel("y [m]")
            panel.axes.add_patch(
                Rectangle(
                    (0, -bay.interior_width / 2),
                    bay.interior_depth,
                    bay.interior_width,
                    fill=False,
                    edgecolor="#987400",
                    linewidth=1.4,
                    zorder=6,
                )
            )
            panel.axes.scatter(
                [target.x],
                [target.y],
                marker="x",
                s=130,
                linewidths=2.5,
                c="#00652b",
                zorder=7,
            )
            panel.axes.annotate(
                "Dock target",
                (target.x, target.y),
                (5, 14),
                textcoords="offset points",
                fontsize=10,
                weight="bold",
                color="#00652b",
                zorder=8,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.9,
                    "pad": 2,
                },
                annotation_clip=True,
            )
        footprints = [
            point
            for state in states
            for point in (
                *vehicle.tractor.footprint(state.tractor_pose),
                *vehicle.trailer.footprint(state.trailer_pose),
            )
        ]
        overview_points = [*route, *footprints, target]
        overview.set_view_bounds(
            Bounds1D(
                min(p.x for p in overview_points) - 2,
                max(p.x for p in overview_points) + 2,
            ),
            Bounds1D(
                min(p.y for p in overview_points) - 2,
                max(p.y for p in overview_points) + 2,
            ),
        )
        direction = "Mirrored" if route[-1].y < target.y else "Original"
        figure.text(
            0.06,
            0.95,
            f"Gymnasium 2D · PPO · {direction} approach",
            fontsize=20,
            weight="bold",
        )
        figure.text(
            0.06, 0.91, f"Validation seed {episode.seed} · 3x playback", fontsize=11
        )
        telemetry = figure.text(0.74, 0.23, "", va="top", fontsize=12, linespacing=1.5)
        panels = (view, overview)
    else:
        view = TopDownView(vehicle, dock, title=f"{title} | Seed {episode.seed} | 3x")
        panels = (view,)

    canvas = FigureCanvasAgg(view.figure)
    for panel in panels:
        panel.set_route(route)
        panel.set_obstacles(built.obstacles)

    def draw_frame(state: VehicleState, note: str) -> NDArray[np.uint8]:
        if landscape:
            tail = vehicle.trailer.rear_face(state.trailer_pose)
            rig = [
                *vehicle.tractor.footprint(state.tractor_pose),
                *vehicle.trailer.footprint(state.trailer_pose),
            ]
            if abs(tail.x - target.x) <= 5 and abs(tail.y - target.y) <= 3:
                rig.append(target)
            left, right = min(p.x for p in rig), max(p.x for p in rig)
            bottom, top = min(p.y for p in rig), max(p.y for p in rig)
            width = max(13.0, right - left + 3.0, (top - bottom + 2.0) * 1.45)
            half_height = width / 2.9
            cx, cy = (left + right) / 2, (bottom + top) / 2
            view.set_view_bounds(
                Bounds1D(cx - width / 2, cx + width / 2),
                Bounds1D(cy - half_height, cy + half_height),
            )
            distance = np.hypot(tail.x - target.x, tail.y - target.y)
            telemetry.set_text(
                f"{note}\nTime  {state.simulation_time:.1f} s\n"
                f"Tail to target  {distance:.2f} m"
            )
        for panel in panels:
            panel.update(state, note=note)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3]

    dt = vehicle.timing.controller_period
    try:
        with MP4Recorder(path, fps=3.0 / (FRAME_INTERVAL * dt)) as recorder:
            for state in states[:-1:FRAME_INTERVAL]:
                recorder.append(draw_frame(state, "Reversing"))
            note = (
                "Full rig docked"
                if result.diagnostics is not None
                and result.diagnostics.full_rig_success
                else "Trailer docked"
                if result.success
                else result.outcome.replace("_", " ").capitalize()
            )
            recorder.append(draw_frame(states[-1], note))
            recorder.hold_last(2.0)
            print(
                f"{path}: {result.outcome}, {result.steps} steps,"
                f" {recorder.frame_count} frames"
            )
    finally:
        plt.close(view.figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/mujoco_replays")
    )
    parser.add_argument("--bundle", type=Path, help="replay a portable PPO model")
    parser.add_argument("--backend", choices=("2d", "3d"), default="3d")
    parser.add_argument(
        "--landscape",
        action="store_true",
        help="use a close-up and route overview for 2D",
    )
    parser.add_argument("--seed", type=int, default=100000, help="bundle replay start")
    parser.add_argument("--output", type=Path, help="bundle replay MP4 destination")
    parser.add_argument(
        "--report-montage",
        type=Path,
        help="extract a report figure from the existing perturbed replay",
    )
    arguments = parser.parse_args(argv)
    if arguments.bundle is not None:
        if arguments.output is None:
            parser.error("--bundle requires --output")
        if arguments.landscape and arguments.backend != "2d":
            parser.error("--landscape requires --backend 2d")
        bundle = load_bundle(arguments.bundle)
        record_bundle = record_gymnasium if arguments.backend == "2d" else record
        simulator = "Gymnasium 2D" if arguments.backend == "2d" else "MuJoCo"
        record_bundle(
            arguments.output,
            f"{simulator} | PPO | {bundle.path.name.removesuffix('.dockpolicy.zip')}",
            bundle.scenario,
            bundle.load_policy(),
            resolve_episode(bundle.scenario, arguments.seed),
            bundle.max_episode_steps,
            **({"landscape": True} if arguments.landscape else {}),
        )
        return
    output = arguments.output_dir
    if arguments.report_montage is not None:
        save_report_montage(output / PERTURBED_VIDEO, arguments.report_montage)
        return
    bundle = load_bundle(BUNDLE)
    policy = bundle.load_policy()
    record(
        output / "ppo_gentle_curve_100k.mp4",
        "MuJoCo | 2D-trained PPO | Gentle curve",
        bundle.scenario,
        policy,
        resolve_episode(bundle.scenario, 100000),
        bundle.max_episode_steps,
    )
    case = yaml.safe_load(TRANSFER.read_text(encoding="utf-8"))
    nearby = Scenario.from_dict(case["scenario"])
    perturbed = next(
        ResolvedEpisode.from_dict(episode)
        for episode in case["resolved_episodes"]
        if episode["seed"] == 100002
    )
    record(
        output / PERTURBED_VIDEO,
        "MuJoCo | 2D-trained PPO | Perturbed start",
        nearby,
        policy,
        perturbed,
        bundle.max_episode_steps,
    )
    straight = Scenario.load("configs/scenarios/straight_open_dock_v1.yaml")
    record(
        output / "straight_reverse_zero_steering.mp4",
        "MuJoCo | Straight reverse | Zero steering",
        straight,
        straight_reverse_policy,
        resolve_episode(straight, 100000),
    )


if __name__ == "__main__":
    main()
