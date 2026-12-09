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
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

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
    view = TopDownView(vehicle, dock, title=f"{title} | Seed {episode.seed} | 3x")
    canvas = FigureCanvasAgg(view.figure)
    view.set_route(episode.reference_path.points)
    view.set_obstacles(built.obstacles)
    dt = vehicle.timing.controller_period
    try:
        with MP4Recorder(path, fps=3.0 / (FRAME_INTERVAL * dt)) as recorder:
            for state in states[:-1:FRAME_INTERVAL]:
                view.update(state, note="PPO reversing")
                canvas.draw()
                recorder.append(np.asarray(canvas.buffer_rgba())[:, :, :3])
            view.update(states[-1], note="Docked" if result.success else result.outcome)
            canvas.draw()
            recorder.append(np.asarray(canvas.buffer_rgba())[:, :, :3])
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
