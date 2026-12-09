"""Record PPO, NMPC and LQR on one frozen episode in the 2D and MuJoCo simulators.

args: bundle scenario seed output_dir methods(comma) backends(comma)
"""
import sys
from math import degrees
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageDraw, ImageFont

from trailer_docking.core.geometry import Bounds1D
from trailer_docking.evaluation.episodes import resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training import methods as training_methods
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import FRAME_INTERVAL
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.visualization.topdown import TopDownView

bundle_path, scenario_path, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
METHODS, BACKENDS = sys.argv[5].split(","), sys.argv[6].split(",")
TAG = sys.argv[7] if len(sys.argv) > 7 else f"yard-docking_seed{seed}"
CAPTION = sys.argv[8] if len(sys.argv) > 8 else f"seed {seed}"
SPEEDUP = 4.0
LABELS = {"ppo": "PPO (trained policy)", "nmpc": "NMPC", "lqr": "LQR"}
SIMS = {"2d": "2D kinematic simulator", "3d": "MuJoCo 3D simulator"}

scenario = Scenario.load(scenario_path)
built = scenario.build()
episode = resolve_episode(scenario, seed)
OBSTACLES = (scenario.obstacle_layouts[episode.obstacle_layout]
             if scenario.obstacle_layouts and episode.obstacle_layout is not None else built.obstacles)
dt = built.vehicle.timing.controller_period
fps = SPEEDUP / (FRAME_INTERVAL * dt)
out.mkdir(parents=True, exist_ok=True)


def controller(method):
    if method == "ppo":
        return dict(policy=load_bundle(bundle_path).load_policy())
    factory = training_methods.nmpc_controller_factory() if method == "nmpc" else training_methods.lqr_controller_factory()
    return dict(policy=None, controller_factory=factory)


def outcome_text(result):
    return "Docked" if result.success else f"Failed: {result.outcome.replace('_', ' ')}"


def run(method, backend, **callbacks):
    options = controller(method)
    policy = options.pop("policy")
    (result,) = run_docking_test(scenario, policy, episodes=1, seed=episode.seed, max_episode_steps=None,
                                 backend=backend, resolved_episodes=(episode,), **options, **callbacks)
    return result


def record_2d(method, path):
    states = []
    result = run(method, "2d", on_state=states.append)
    view = TopDownView(built.vehicle, built.dock, title=f"{LABELS[method]} | {SIMS['2d']} | {CAPTION} | {SPEEDUP:g}x")
    canvas = FigureCanvasAgg(view.figure)
    view.set_route(episode.reference_path.points)
    view.set_obstacles(OBSTACLES)
    xs = [q.x for s in states for q in (s.tractor_pose, s.trailer_pose)] + [o.x for o in OBSTACLES]
    ys = [q.y for s in states for q in (s.tractor_pose, s.trailer_pose)] + [o.y for o in OBSTACLES]
    half = max(max(abs(min(ys)), abs(max(ys))) + 10.0, 0.75 * (max(xs) + 14.0) / 2.0)
    view.set_view_bounds(Bounds1D(-3.0, max(xs) + 11.0), Bounds1D(-half, half))
    try:
        with MP4Recorder(path, fps=fps) as recorder:
            for state in states[:-1:FRAME_INTERVAL]:
                view.update(state, note=f"{LABELS[method]} driving  t={state.simulation_time:.0f} s")
                canvas.draw()
                recorder.append(np.asarray(canvas.buffer_rgba())[:, :, :3])
            view.update(states[-1], note=f"{outcome_text(result)}  t={states[-1].simulation_time:.0f} s")
            canvas.draw()
            recorder.append(np.asarray(canvas.buffer_rgba())[:, :, :3])
            recorder.hold_last(2.5)
    finally:
        plt.close(view.figure)
    return result


def record_3d(method, path):
    heading, body = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    holder = {}

    def decorate(frame, status):
        state = holder["state"]
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 62), fill="#142130")
        draw.text((14, 7), f"{LABELS[method]} | {SIMS['3d']}", fill="white", font=heading)
        draw.text((14, 37), f"{CAPTION} | policy/controller developed in 2D | {SPEEDUP:g}x playback", fill="#d8e6f3", font=body)
        draw.rectangle((0, image.height - 34, image.width, image.height), fill="#142130")
        draw.text((14, image.height - 27),
                  f"{status} | sim time {state.simulation_time:.1f} s | articulation {degrees(state.articulation_angle):+.1f} deg",
                  fill="#a8efbb" if status == "Docked" else "#d8e6f3", font=body)
        return np.asarray(image)

    with MP4Recorder(path, fps=fps) as recorder:
        def on_frame(frame):
            holder["frame"] = frame
            if "state" in holder:
                recorder.append(decorate(frame, "Driving"))

        result = run(method, "3d", on_state=lambda s: holder.__setitem__("state", s), on_frame=on_frame)
        recorder.append(decorate(holder["frame"], outcome_text(result)))
        recorder.hold_last(2.5)
    return result


for backend in BACKENDS:
    for method in METHODS:
        name = f"{method.upper()}_{'2D-kinematic' if backend == '2d' else '3D-MuJoCo'}_{TAG}.mp4"
        path = out / name
        if path.exists():
            path.unlink()
        try:
            result = (record_2d if backend == "2d" else record_3d)(method, path)
            print(f"{name}: {result.outcome}, {result.steps} steps, lateral {result.final_lateral_error:+.2f} m", flush=True)
        except Exception as error:  # report and continue with the other recordings
            print(f"{name}: ERROR {type(error).__name__}: {str(error)[:300]}", flush=True)
