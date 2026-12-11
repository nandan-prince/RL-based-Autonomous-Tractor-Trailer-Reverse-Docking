"""Render three angles of a single frozen submission maneuver for review."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from record_submission_3d import CATALOG, DEFAULT, PLAYBACK, read_yaml

from trailer_docking.core.state import VehicleState
from trailer_docking.evaluation.episodes import ResolvedEpisode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.visualization.render3d import MujocoFrameRenderer

ANGLE_LABELS = ("A  High oblique overview", "B  Low follow camera", "C  Near top-down")


def preview(root: Path, case: dict[str, Any]) -> None:
    scenario = Scenario.from_dict(case["scenario"])
    episode = ResolvedEpisode.from_dict(case["episode"])
    route = episode.reference_path.points
    bundle = load_bundle(CATALOG / "yard-b4-hard-layouts.dockpolicy.zip")
    vehicle = scenario.build().vehicle
    span = vehicle.trailer.hitch_to_axle + vehicle.tractor.footprint_x.maximum
    # Fit both the marked route and the parked rig in the stationary views.
    x_extent = [point.x for point in route] + [episode.tractor_pose.x, 0.0]
    y_extent = [point.y for point in route] + [episode.tractor_pose.y, 0.0]
    center = (
        (min(x_extent) + max(x_extent)) / 2,
        (min(y_extent) + max(y_extent)) / 2,
        0.0,
    )
    distance = max(max(x_extent) - min(x_extent), max(y_extent) - min(y_extent))
    distance = 1.8 * (distance + span)
    stride = 6
    fps = PLAYBACK / (stride * vehicle.timing.controller_period)
    font = ImageFont.load_default(size=17)

    root.mkdir(parents=True, exist_ok=False)
    env: ScenarioDockingEnv
    renderer: MujocoFrameRenderer | None = None
    frames = 0
    index = -1
    still: list[np.ndarray] = []
    best = float("inf")
    cameras = [mujoco.MjvCamera() for _ in ANGLE_LABELS]
    for cam, azimuth, elevation in zip(
        cameras,
        (70, 120, 90),
        (-52, -27, -82),
        strict=True,
    ):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = center
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation

    def create(*args: Any, **kwargs: Any) -> ScenarioDockingEnv:
        nonlocal env
        env = ScenarioDockingEnv(*args, **kwargs)
        return env

    with ExitStack() as stack:
        recorders = [
            stack.enter_context(MP4Recorder(root / f"camera_{label[0]}.mp4", fps=fps))
            for label in ANGLE_LABELS
        ]

        def render(state: VehicleState) -> None:
            nonlocal renderer, frames, index, still, best
            index += 1
            if index % stride:
                return
            simulator = env.task_env.simulator
            if renderer is None:
                renderer = MujocoFrameRenderer(simulator.model)
                stack.callback(renderer.close)
            pose = state.tractor_pose
            trailer = state.trailer_pose
            cameras[1].lookat[:] = (
                (pose.x + trailer.x) / 2,
                (pose.y + trailer.y) / 2,
                0.7,
            )
            cameras[1].distance = 2.5 * span
            images = []
            for cam, label, recorder in zip(
                cameras, ANGLE_LABELS, recorders, strict=True
            ):
                picture = Image.fromarray(
                    renderer.render(simulator.data, route, camera=cam)
                )
                label_draw = ImageDraw.Draw(picture)
                label_draw.rectangle((0, 0, picture.width, 38), fill="#142130")
                label_draw.text(
                    (12, 10),
                    f"{label}  |  t={state.simulation_time:.1f}s",
                    fill="white",
                    font=font,
                )
                frame = np.asarray(picture)
                recorder.append(frame)
                images.append(frame)
            frames += 1
            if (gap := abs(state.simulation_time - 47.0)) < best:
                still, best = images, gap

        (result,) = run_docking_test(
            scenario,
            bundle.load_policy(),
            backend="3d",
            seed=episode.seed,
            resolved_episodes=(episode,),
            max_episode_steps=case["max_episode_steps"],
            environment_factory=create,
            on_state=render,
        )
        for recorder in recorders:
            recorder.hold_last(1.5)
    Image.fromarray(np.hstack(still)).save(root / "camera_comparison.png")
    print(
        f"Same maneuver in three views: {result.outcome}, {frames} frames each",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identifier = read_yaml(DEFAULT)["experiment_id"]
    cases = read_yaml(Path("results") / identifier / "resolved_cases.yaml")
    case = next(item for item in cases if item["case"] == "yard-detour")
    preview(args.output, case)


if __name__ == "__main__":
    main()
