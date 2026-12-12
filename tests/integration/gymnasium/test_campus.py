"""Gymnasium and static geometry checks for the forty-door campus."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import trailer_docking.environments  # noqa: F401
from trailer_docking.core.state import Point2D
from trailer_docking.environments.campus import CampusDockingEnv


@pytest.mark.parametrize("door", [10, 30])
def test_registered_campus_api_and_straight_docking(door: int) -> None:
    with gym.make("CampusDocking-v0", door=door) as env:
        task = env.unwrapped
        assert isinstance(task, CampusDockingEnv)
        check_env(task, skip_render_check=True)
        observation, info = env.reset(seed=17)
        assert env.observation_space.contains(observation)
        assert info["dock_door"] == door
        assert info["campus_id"] == "ltl-service-center-40-v1"
        assert len(task.campus.manifest(task.dock)) == 40
        assert len(task.campus.parked(task.vehicle, task.dock)) == 79
        assert {bound.span for bound in task.campus.bounds()} == {200.0, 320.0}
        for _ in range(400):
            _, _, terminated, truncated, info = env.step(
                np.array([0, -1], dtype=np.float32)
            )
            if terminated or truncated:
                break
        assert terminated and not truncated
        assert info["termination_reason"] == "success"


def test_campus_render_and_alternate_start() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    with gym.make("CampusDocking-v0", door=30, render_mode="rgb_array") as env:
        task = env.unwrapped
        assert isinstance(task, CampusDockingEnv)
        original_path = task.path
        tail = task.campus.to_site(Point2D(32, 0))
        env.reset(options={"start_tail": (tail.x, tail.y, 180, 0)})
        assert task.path != original_path
        assert task.campus.to_site(task.path.points[-1]) == tail
        previous = task.state
        with pytest.raises(ValueError, match="invalid campus start"):
            env.reset(options={"start_tail": (-15, 0, 90, 0)})
        assert task.state == previous
        image = env.render()
        assert image.ndim == 3 and image.shape[-1] == 3
        assert {label.get_text() for label in task.figure.axes[0].texts} >= {"01", "40"}
    with pytest.raises(ValueError, match="free numbered"):
        gym.make("CampusDocking-v0", door=1)
