"""Record one frozen full-size PPO quarter-arc rollout in each simulator."""

import argparse
import csv
import json
import subprocess
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from math import degrees, hypot, isclose
from pathlib import Path

import numpy as np
import yaml
from export_gymnasium_gifs import encode_gif
from PIL import Image, ImageDraw, ImageFont
from render_slide2_mujoco import check_model, style_truck
from submission_topdown import record_topdown

from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.visualization.render3d import MujocoFrameRenderer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = (
    ROOT / "configs/experiments/20261209-2251_ppo_policy2_quarter_arc_transfer.yaml"
)


def replay(
    scenario,
    episode,
    bundle,
    config,
    backend,
    video,
    artifacts,
    *,
    controller_factory=None,
):
    env = None
    states = []
    renderer = None
    stride = 6
    playback = config["playback"]
    title = config.get(
        "title",
        f"Policy {config.get('policy_number', 2)} PPO · Original-side 90° curve",
    )
    dt = scenario.build().vehicle.timing.controller_period
    scene_path = artifacts / "render_scene.xml"
    track = artifacts / f"{backend}_tracking.csv"

    def create_env(*args, **kwargs):
        nonlocal env
        env = ScenarioDockingEnv(*args, **kwargs)
        return env

    with ExitStack() as stack:
        if backend == "3d":
            import mujoco

            recording = stack.enter_context(
                MP4Recorder(video, fps=playback / (stride * dt))
            )
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = (26, config.get("camera_lateral", 9), 0.6)
            camera.distance, camera.azimuth, camera.elevation = 62, 112, -52
            follow = config.get("follow_camera", False)
            if follow:
                camera.distance, camera.azimuth, camera.elevation = 32, 121, -47
            title_font = ImageFont.load_default(size=28)
            caption_font = ImageFont.load_default(size=20)
            visual_model = visual_data = last_frame = None

            def paint(state, status):
                image = Image.fromarray(last_frame)
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 52), fill="#142130")
                draw.text(
                    (15, 8), f"MuJoCo 3D · {title}", font=title_font, fill="white"
                )
                draw.rectangle(
                    (0, image.height - 37, image.width, image.height), fill="#142130"
                )
                draw.text(
                    (15, image.height - 31),
                    f"{status}   |   {state.simulation_time:.1f} s simulated   |   "
                    f"Hitch {degrees(state.articulation_angle):+.1f}°   |   "
                    f"{playback}x playback",
                    font=caption_font,
                    fill="white",
                )
                return np.asarray(image)

            def capture(state, *, final=False):
                nonlocal renderer, visual_model, visual_data, last_frame
                simulator = env.task_env.simulator
                if renderer is None:
                    scene = ET.fromstring(simulator.xml)
                    style_truck(scene, env.built.vehicle)
                    ET.SubElement(
                        scene.find("visual"), "global", offwidth="960", offheight="540"
                    )
                    scene_path.write_text(
                        ET.tostring(scene, encoding="unicode"), encoding="utf-8"
                    )
                    visual_model = mujoco.MjModel.from_xml_path(str(scene_path))
                    check_model(simulator.model, visual_model, env.built.obstacles)
                    visual_data = mujoco.MjData(visual_model)
                    renderer = MujocoFrameRenderer(visual_model, width=960, height=540)
                    stack.callback(renderer.close)
                visual_data.qpos[:] = simulator.data.qpos
                mujoco.mj_forward(visual_model, visual_data)
                if follow:
                    tractor, trailer = state.tractor_pose, state.trailer_pose
                    camera.lookat[:] = (
                        (tractor.x + trailer.x) / 2,
                        (tractor.y + trailer.y) / 2,
                        0.7,
                    )
                last_frame = renderer.render(
                    visual_data, episode.reference_path.points, camera=camera
                )
                if not final:
                    phase = (
                        "Forward"
                        if state.longitudinal_speed > 0.01
                        else (
                            "Reversing"
                            if state.longitudinal_speed < -0.01
                            else "Stationary"
                        )
                    )
                    recording.append(paint(state, phase))

        def on_state(state):
            states.append(state)
            if backend == "3d" and (len(states) - 1) % stride == 0:
                capture(state)

        (result,) = run_docking_test(
            scenario,
            None if bundle is None else bundle.load_policy(),
            controller_factory=controller_factory,
            backend=backend,
            resolved_episodes=(episode,),
            max_episode_steps=config["max_episode_steps"],
            environment_factory=create_env,
            tracking_csv=track,
            on_state=on_state,
        )
        outcome = (
            "Docked" if result.success else result.outcome.replace("_", " ").title()
        )
        if backend == "2d":
            record_topdown(
                video,
                env,
                states,
                episode.reference_path.points,
                f"Gymnasium 2D · {title}",
                f"Full-size rig  •  seed {episode.seed}  •  {playback}x playback",
                outcome,
                playback,
            )
        else:
            final_state = states[-1]
            capture(final_state, final=True)
            recording.append(paint(final_state, outcome))
            recording.hold_last(2.0)

    final = states[-1]
    target = scenario.build().dock.geometry.target_position
    tail = env.built.vehicle.trailer.rear_face(final.trailer_pose)
    return {
        "backend": backend,
        **result.to_dict(),
        "final_tail_to_target_m": hypot(tail.x - target.x, tail.y - target.y),
        "forward_distance_m": sum(
            max(0.0, state.longitudinal_speed) * dt for state in states
        ),
        "video": str(video.relative_to(ROOT)),
        "tracking_csv": str(track.relative_to(ROOT)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scenario = replace(
        Scenario.load(config["scenario"]), action_mode=config["action_mode"]
    )
    episode = resolve_episode(scenario, config["seed"])
    if original_path := config.get("mirror_of"):
        original = ResolvedEpisode.from_dict(
            yaml.safe_load((ROOT / original_path).read_text(encoding="utf-8"))
        )
        pose, base = episode.tractor_pose, original.tractor_pose
        assert all(
            isclose(new, reflected, abs_tol=1e-10)
            for new, reflected in (
                (pose.x, base.x),
                (pose.y, -base.y),
                (pose.yaw, -base.yaw),
                (episode.trailer_yaw, -original.trailer_yaw),
                (episode.steering_angle, -original.steering_angle),
                (episode.trailer_hitch_to_axle, original.trailer_hitch_to_axle),
            )
        )
        assert episode.reference_path.directions == original.reference_path.directions
        assert all(
            isclose(new.x, old.x, abs_tol=1e-10)
            and isclose(new.y, -old.y, abs_tol=1e-10)
            for new, old in zip(
                episode.reference_path.points,
                original.reference_path.points,
                strict=True,
            )
        )
    if matched_path := config.get("match_episode"):
        saved = yaml.safe_load((ROOT / matched_path).read_text(encoding="utf-8"))
        matched = ResolvedEpisode.from_dict(saved)
        comparable = (
            replace(
                episode,
                scenario_fingerprint=matched.scenario_fingerprint,
                episode_fingerprint=matched.episode_fingerprint,
            )
            == matched
        )
        if not comparable:
            raise ValueError(
                "resolved start and reference differ from the paired replay"
            )
    bundle = load_bundle(config["checkpoint"])
    assert sha256(bundle.policy_bytes).hexdigest() == config["checkpoint_sha256"]
    assert (
        scenario.planner == "quarter_arc"
        and scenario.action_mode == bundle.scenario.action_mode
    )
    identifier = config["experiment_id"]
    results = ROOT / "results" / identifier
    artifacts = ROOT / "artifacts" / identifier
    media = (
        ROOT
        / "reports/presentation/media"
        / config.get(
            "media_folder", f"policy{config.get('policy_number', 2)}_quarter_arc"
        )
    )
    results.mkdir()
    artifacts.mkdir()
    media.mkdir(parents=True, exist_ok=True)
    if any(media.glob("*.mp4")) or any(media.glob("*.gif")):
        raise FileExistsError(f"{media}: preserve the recordings before running again")
    (results / "resolved_episode.yaml").write_text(
        yaml.safe_dump(episode.to_dict(), sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "experiment_id": identifier,
        "status": "running",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "versions": {
            pkg: version(pkg) for pkg in ("mujoco", "gymnasium", "numpy", "torch")
        },
        "config": str(args.config.resolve().relative_to(ROOT)),
        "checkpoint_sha256": config["checkpoint_sha256"],
        "episode_fingerprint": episode.episode_fingerprint,
        "runs": [],
    }
    if matched_path:
        manifest["same_start_and_route_as"] = matched_path
    if original_path:
        manifest["mirror_of"] = original_path
    manifest_path = results / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    try:
        for backend in config["backends"]:
            video = media / ("gymnasium_2d.mp4" if backend == "2d" else "mujoco_3d.mp4")
            result = replay(
                scenario, episode, bundle, config, backend, video, artifacts
            )
            gif = video.with_suffix(".gif")
            result["gif_frames"] = encode_gif(video, gif)
            result["gif"] = str(gif.relative_to(ROOT))
            manifest["runs"].append(result)
            manifest_path.write_text(
                yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
            )
            print(
                f"{backend}: {result['outcome']} in {result['steps']} steps", flush=True
            )
        manifest["status"] = "complete"
        rows = manifest["runs"]
        with (results / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (results / "summary.json").write_text(
            json.dumps(rows, indent=2) + "\n", encoding="utf-8"
        )
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
