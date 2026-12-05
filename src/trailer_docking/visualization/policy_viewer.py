"""Replay a saved PPO policy in MuJoCo's native interactive viewer."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from threading import Event

from trailer_docking.visualization.viewer import draw_route_3d

KEY_ENTER = 257
KEY_R = 82


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=200002)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    import mujoco.viewer

    from trailer_docking.controllers.base import validate_controller_action
    from trailer_docking.evaluation.episodes import resolve_episode
    from trailer_docking.simulators.mujoco.adapter import MujocoSimulator
    from trailer_docking.training.bundle import load_bundle
    from trailer_docking.training.environment import ScenarioDockingEnv, episode_outcome

    bundle = load_bundle(args.bundle)
    policy = bundle.load_policy()
    episode = resolve_episode(bundle.scenario, args.seed)
    env = ScenarioDockingEnv(
        bundle.scenario, backend="3d", max_episode_steps=bundle.max_episode_steps
    )
    play = Event()
    reset = Event()

    def handle_key(key: int) -> None:
        if key == KEY_ENTER:
            (play.clear if play.is_set() else play.set)()
        elif key == KEY_R:
            reset.set()

    try:
        options = {"resolved_episode": episode}
        observation, _ = env.reset(seed=args.seed, options=options)
        simulator = env.task_env.simulator
        assert isinstance(simulator, MujocoSimulator)
        route = env.reference_path.points
        xs = [point.x for point in route]
        ys = [point.y for point in route]
        with mujoco.viewer.launch_passive(
            simulator.model, simulator.data, key_callback=handle_key
        ) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = (
                    (min(xs) + max(xs)) / 2,
                    (min(ys) + max(ys)) / 2,
                    0.5,
                )
                viewer.cam.distance = max(12.0, (max(xs) - min(xs)) * 1.65)
                viewer.cam.azimuth = 90.0
                viewer.cam.elevation = -65.0
                draw_route_3d(viewer, route)
            print(
                f"PPO in MuJoCo · seed {args.seed}"
                " · Enter to play or pause · R to reset",
                flush=True,
            )
            finished = False
            while viewer.is_running():
                started = time.perf_counter()
                if reset.is_set():
                    reset.clear()
                    play.clear()
                    with viewer.lock():
                        observation, _ = env.reset(seed=args.seed, options=options)
                    finished = False
                if play.is_set() and not finished:
                    action = validate_controller_action(policy(observation))
                    with viewer.lock():
                        observation, _, terminated, truncated, info = env.step(action)
                    finished = terminated or truncated
                    if finished:
                        play.clear()
                        simulation_time = env.state.simulation_time
                        print(
                            f"{episode_outcome(info)} at {simulation_time:.1f} s"
                            f" · full rig: {bool(info['full_rig_success'])}",
                            flush=True,
                        )
                viewer.sync()
                period = (
                    simulator.controller_period / args.speed
                    if play.is_set()
                    else 1 / 30
                )
                time.sleep(max(0.0, period - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
