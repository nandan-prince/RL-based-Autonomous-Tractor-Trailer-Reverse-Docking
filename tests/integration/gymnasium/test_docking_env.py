"""Gymnasium API, episode-event, action, rendering, and stability tests."""

from dataclasses import replace
from math import exp

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from trailer_docking.core.state import Point2D, Pose2D
from trailer_docking.environments import (  # registers TrailerDocking-v0
    DockingTaskSettings,
    TrailerDockingEnv,
)
from trailer_docking.environments.task import aligned_pose_for_docking_point
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.paths import straight_reference
from trailer_docking.training.environment import ScenarioDockingEnv


def test_gymnasium_checker_and_registration() -> None:
    env = TrailerDockingEnv()
    check_env(env, skip_render_check=True)
    env.close()
    registered = gym.make("TrailerDocking-v0")
    assert isinstance(registered.unwrapped, TrailerDockingEnv)
    registered.close()


def test_fixed_reverse_action_advances_one_controller_period() -> None:
    env = TrailerDockingEnv()
    observation, info = env.reset(seed=1)
    start_x = env.state.tractor_pose.x
    assert env.observation_space.contains(observation)
    for _ in range(5):
        observation, reward, terminated, truncated, info = env.step(
            np.array([0.0], dtype=np.float32)
        )
    assert env.state.simulation_time == pytest.approx(0.5)
    assert env.state.tractor_pose.x < start_x
    assert env.state.longitudinal_speed == pytest.approx(-0.2)
    assert reward > 0.0
    assert not terminated and not truncated
    assert sum(info["reward_terms"].values()) == pytest.approx(reward)
    env.close()


def test_teleop_mode_controls_forward_reverse_and_steering() -> None:
    env = TrailerDockingEnv(action_mode="teleop")
    env.reset(seed=2)
    start_x = env.state.tractor_pose.x
    for _ in range(8):
        env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert env.state.tractor_pose.x > start_x
    assert env.state.steering_angle > 0.0
    env.reset(seed=2)
    for _ in range(8):
        env.step(np.array([-1.0, -1.0], dtype=np.float32))
    assert env.state.tractor_pose.x < start_x
    assert env.state.steering_angle < 0.0
    env.close()


def test_seeded_randomized_reset_is_reproducible() -> None:
    first = TrailerDockingEnv()
    second = TrailerDockingEnv()
    first_observation, _ = first.reset(seed=47, options={"randomize": True})
    second_observation, _ = second.reset(seed=47, options={"randomize": True})
    assert first.state.to_dict() == second.state.to_dict()
    np.testing.assert_array_equal(first_observation, second_observation)
    assert first.path == second.path
    first.close()
    second.close()


def test_explicit_reference_path_is_independent_of_initial_state() -> None:
    env = TrailerDockingEnv()
    goal = env.dock.geometry.target_position
    start_x = env.dock.geometry.interior_depth + env.settings.start_standoff
    fixed = straight_reference(goal, Point2D(start_x, 0.0))
    pose = aligned_pose_for_docking_point(env.vehicle, Point2D(start_x, 0.4), 0.0)
    _, info = env.reset(
        options={
            "tractor_pose": pose,
            "trailer_yaw": 0.0,
            "reference_path": fixed,
        }
    )
    assert env.path is fixed
    assert env.tracking.lateral_error == pytest.approx(0.4)
    assert info["reference_path_length"] == pytest.approx(fixed.length)
    with pytest.raises(ValueError, match="reference_path"):
        env.reset(options={"reference_path": "not-a-path"})
    env.close()


def test_tail_improvement_reward_and_double_deviation_penalty() -> None:
    """Moving the trailer tail toward the line pays; mirror drift costs twice."""

    def accumulated(action: float) -> float:
        env = TrailerDockingEnv()
        goal = env.dock.geometry.target_position
        start = Point2D(10.0, 0.0)
        path = straight_reference(goal, start)
        pose = aligned_pose_for_docking_point(env.vehicle, Point2D(start.x, 0.4), 0.0)
        env.reset(
            options={
                "tractor_pose": pose,
                "trailer_yaw": 0.0,
                "reference_path": path,
            }
        )
        total = 0.0
        for _ in range(50):
            _, _, terminated, truncated, info = env.step(
                np.array([action], dtype=np.float32)
            )
            total += info["reward_terms"]["lateral_improvement"]
            if terminated or truncated:
                break
        env.close()
        return total

    toward = accumulated(1.0)
    away = accumulated(-1.0)
    assert toward > 0.0
    assert away < 0.0
    assert away == pytest.approx(-2.0 * toward)


@pytest.mark.parametrize(
    ("lateral", "speed", "multiplier"),
    [(0.0, -1.0, 1.0), (0.3, -1.0, 0.5), (0.3, 1.0, 1.0)],
)
def test_arc_progress_gate_only_discounts_positive_off_path_progress(
    lateral: float, speed: float, multiplier: float
) -> None:
    configs = (
        "configs/environments/gymnasium_open_arc_v1.yaml",
        "configs/environments/gymnasium_open_arc_gated_progress_v1.yaml",
    )
    baseline, gated = (
        TrailerDockingEnv(task_path=config, action_mode="teleop") for config in configs
    )
    try:
        path = straight_reference(
            baseline.dock.geometry.target_position, Point2D(12, 0)
        )
        pose = aligned_pose_for_docking_point(
            baseline.vehicle, Point2D(10, lateral), 0.0
        )
        options = {"tractor_pose": pose, "trailer_yaw": 0.0, "reference_path": path}
        for env in (baseline, gated):
            env.reset(options=options)
        action = np.array([0.0, speed], dtype=np.float32)
        expected_obs, _, expected_end, expected_timeout, expected = baseline.step(
            action
        )
        obs, _, end, timeout, actual = gated.step(action)
        np.testing.assert_array_equal(obs, expected_obs)
        assert (end, timeout) == (expected_end, expected_timeout)
        assert gated.state == baseline.state
        expected_terms = dict(expected["reward_terms"])
        actual_terms = dict(actual["reward_terms"])
        progress = expected_terms.pop("progress")
        assert progress * speed < 0
        assert actual_terms.pop("progress") == pytest.approx(progress * multiplier)
        assert actual_terms == expected_terms
    finally:
        baseline.close()
        gated.close()


@pytest.mark.parametrize(
    ("error", "previous_error_delta", "progress", "expected"),
    [
        (0.0, 0.0, 0.02, (0.20, 0.0, 0.0)),
        (0.30, 0.0, 0.02, (0.10, -0.10, 0.0)),
        (0.30, 0.02, 0.02, (0.10, -0.10, 0.10)),
        (0.30, -0.02, 0.02, (0.10, -0.10, -0.10)),
        (0.60, 0.10, 5.0, (0.04, -0.16, 0.10)),
        (0.60, 0.0, -0.02, (-0.20, -0.16, 0.0)),
    ],
)
def test_balanced_tracking_reward_step_scales(
    error: float,
    previous_error_delta: float,
    progress: float,
    expected: tuple[float, float, float],
) -> None:
    scenario = Scenario.load(
        "configs/scenarios/open_dock_arc_30_balanced_reward_v1.yaml"
    )
    env = ScenarioDockingEnv(scenario)
    try:
        env.reset(seed=0)
        task = env.task_env
        task.tracking = replace(task.tracking, lateral_error=error)
        task._previous_distance = task.tracking.distance_to_goal + progress
        width = task.dock.geometry.interior_width
        task._previous_lateral_distance = (error + previous_error_delta) / width
        task._reward(task.state)
        assert tuple(
            task._reward_terms[key]
            for key in ("progress", "lateral", "lateral_improvement")
        ) == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("angle", "movement", "expected"),
    [
        (0, 0.02, 0.20),
        (10, 0.02, 0.20),
        (15, 0.02, 0.10),
        (20, 0.02, 0.0),
        (-25, 0.02, 0.0),
        (25, -0.02, -0.20),
    ],
)
def test_heading_gate_preserves_negative_progress(angle, movement, expected):
    scenario = Scenario.load("configs/scenarios/open_dock_arc_30_heading_v1.yaml")
    env = ScenarioDockingEnv(scenario)
    try:
        task = env.task_env
        task.tracking = replace(
            task.tracking, lateral_error=0.0, trailer_heading_error=np.deg2rad(angle)
        )
        task._previous_distance = task.tracking.distance_to_goal + movement
        task._reward(task.state)
        assert task._reward_terms["progress"] == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("error", "expected"),
    [(0.0, 0.0), (0.30, -0.20), (-0.60, -0.80), (0.90, -1.60)],
)
def test_convex_drift_preset_costs(error: float, expected: float) -> None:
    scenario = Scenario.load("configs/scenarios/open_dock_arc_30_convex_drift_v1.yaml")
    env = ScenarioDockingEnv(scenario)
    try:
        env.reset(seed=0)
        task = env.task_env
        task.tracking = replace(task.tracking, lateral_error=error)
        task.status = replace(
            task.status,
            errors=replace(task.status.errors, longitudinal=4.0, lateral=3.0),
        )
        task._reward(task.state)
        assert task._reward_terms["lateral"] == pytest.approx(expected)
        assert task._reward_terms["dock_position"] == pytest.approx(-0.005)
    finally:
        env.close()


def test_paper_gaussian_reward_preserves_ungated_progress_and_events() -> None:
    env = ScenarioDockingEnv(
        Scenario.load("configs/scenarios/open_dock_arc_30_paper_gaussian_v1.yaml")
    )
    try:
        env.reset(seed=0)
        task = env.task_env
        task.tracking = replace(
            task.tracking,
            tractor_heading_error=-0.2,
            trailer_heading_error=0.4,
            lateral_error=0.6,
        )
        task._previous_distance = task.tracking.distance_to_goal + 0.02
        task.status = replace(task.status, out_of_bounds=True)
        total = task._reward(task.state)
        tracking = exp(-(0.2**2 + 0.4**2 + 0.6**2))
        assert task._reward_terms == pytest.approx(
            {
                "tracking_gaussian": tracking,
                "progress": 0.2,
                "success": 0.0,
                "collision": 0.0,
                "jackknife": 0.0,
                "out_of_bounds": -50.0,
            }
        )
        assert total == pytest.approx(tracking + 0.2 - 50.0)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("progress", "heading", "credit", "cost"),
    [
        (0.02, 0.0, 0.2, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (0.02, 20.0, 0.2 * exp(-2), -0.2 * (1 - exp(-2))),
        (0.0, -20.0, 0.0, -0.2 * (1 - exp(-2))),
        (-0.02, 20.0, -0.2, -0.2 * (1 - exp(-2))),
    ],
)
def test_aligned_progress_reward(progress, heading, credit, cost) -> None:
    env = ScenarioDockingEnv(
        Scenario.load("configs/scenarios/open_dock_arc_30_alignment_progress_v1.yaml")
    )
    try:
        env.reset(seed=0)
        task = env.task_env
        task.tracking = replace(
            task.tracking,
            tractor_heading_error=0.0,
            trailer_heading_error=np.deg2rad(heading),
            lateral_error=0.0,
        )
        task._previous_distance = task.tracking.distance_to_goal + progress
        task._reward(task.state)
        assert task._reward_terms["progress"] == pytest.approx(credit)
        assert task._reward_terms["misalignment"] == pytest.approx(cost)
        assert "tracking_gaussian" not in task._reward_terms
    finally:
        env.close()


def test_dock_proximity_credits_side_approach_and_reverses_on_failure() -> None:
    env = ScenarioDockingEnv(
        Scenario.load("configs/scenarios/open_dock_arc_30_alignment_proximity_v1.yaml")
    )
    try:
        env.reset(seed=0)
        task = env.task_env
        errors = replace(
            task.status.errors,
            longitudinal=0.0,
            lateral=1.5,
            trailer_yaw=np.deg2rad(70),
        )
        task.status = replace(task.status, errors=errors)
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(7.5)
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == 0.0

        task.status = replace(task.status, errors=replace(errors, lateral=1.0))
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(7.5)
        task.status = replace(task.status, errors=errors)
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(-7.5)
        task.status = replace(task.status, out_of_bounds=True)
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(-7.5)
        assert task._reward_terms["out_of_bounds"] == -50.0
        assert task._reward_terms["success"] == 0.0

        task.status = replace(task.status, out_of_bounds=False)
        task._reward(task.state)
        task._steps = task.settings.max_episode_steps
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(-7.5)

        task.status = replace(
            task.status,
            success=True,
            errors=replace(errors, lateral=0.0, trailer_yaw=0.0),
        )
        task._reward(task.state)
        assert task._reward_terms["dock_proximity"] == pytest.approx(30.0)
        assert task._reward_terms["success"] == 100.0
    finally:
        env.close()


@pytest.mark.parametrize(("depth", "full_park"), [(8.0, True), (6.0, False)])
def test_full_rig_finish_keeps_the_trailer_dock_event(depth, full_park) -> None:
    scenario = Scenario.load(
        "configs/scenarios/open_dock_arc_30_full_rig_finish_v1.yaml"
    )
    built = scenario.build()
    assert built.task.full_rig_finish is not None
    settings = replace(
        built.task,
        full_rig_finish=replace(built.task.full_rig_finish, envelope_depth_m=depth),
    )
    env = TrailerDockingEnv(
        vehicle=built.vehicle,
        dock=built.dock,
        task_settings=settings,
        planner="centerline",
    )
    try:
        goal = built.dock.geometry.target_position
        initial_rear = Point2D(goal.x + 2.1, goal.y)
        pose = aligned_pose_for_docking_point(built.vehicle, initial_rear)
        env.reset(options={"tractor_pose": pose, "trailer_yaw": 0.0})
        alignment_paid = 0.0
        for _ in range(200):
            _, _, terminated, truncated, info = env.step(np.zeros(1, dtype=np.float32))
            alignment_paid += info["reward_terms"]["rig_alignment"]
            if terminated or truncated:
                break
        assert terminated and info["is_success"]
        assert info["full_rig_success"] is full_park
        assert 23.0 < alignment_paid <= 25.0
        assert info["reward_terms"]["success"] == 100.0
        assert info["reward_terms"]["full_rig_bonus"] == 25.0 * full_park
    finally:
        env.close()


def test_near_dock_credit_is_reversible_and_requires_alignment():
    scenario = Scenario.load("configs/scenarios/open_dock_arc_30_near_dock_v1.yaml")
    env = ScenarioDockingEnv(scenario)
    try:
        task = env.task_env
        errors = replace(
            task.status.errors, longitudinal=0.25, lateral=0.0, trailer_yaw=0.0
        )
        task.status = replace(task.status, errors=errors)
        task._reward(task.state)
        assert task._reward_terms["near_dock"] == pytest.approx(30.0)
        task._reward(task.state)
        assert task._reward_terms["near_dock"] == 0.0
        task.status = replace(
            task.status, errors=replace(errors, trailer_yaw=np.deg2rad(20))
        )
        task._reward(task.state)
        assert task._reward_terms["near_dock"] == pytest.approx(-30.0)
        task.status = replace(task.status, errors=errors)
        task._reward(task.state)
        assert task._reward_terms["near_dock"] == pytest.approx(30.0)
        task.status = replace(task.status, out_of_bounds=True)
        task._reward(task.state)
        assert task._reward_terms["near_dock"] == pytest.approx(-30.0)
    finally:
        env.close()


def test_success_collision_jackknife_and_timeout_events(
    vehicle_config, dock_config
) -> None:
    stop = np.array([0.0, 0.0], dtype=np.float32)
    env = TrailerDockingEnv(
        vehicle=vehicle_config, dock=dock_config, action_mode="teleop"
    )
    success_pose = aligned_pose_for_docking_point(
        vehicle_config, dock_config.geometry.target_position
    )
    env.reset(options={"tractor_pose": success_pose, "trailer_yaw": 0.0})
    _, reward, terminated, truncated, info = env.step(stop)
    assert terminated and not truncated and info["termination_reason"] == "success"
    assert reward > 90.0
    with pytest.raises(RuntimeError):
        env.step(stop)

    wall_pose = aligned_pose_for_docking_point(vehicle_config, Point2D(0.0, 0.0))
    env.reset(options={"tractor_pose": wall_pose, "trailer_yaw": 0.0})
    _, reward, terminated, _, info = env.step(stop)
    assert terminated and info["termination_reason"] == "collision"
    assert reward < -90.0

    env.reset(
        options={
            "tractor_pose": Pose2D(
                15.0, 0.0, vehicle_config.limits.articulation_hard_abs_max
            ),
            "trailer_yaw": 0.0,
        }
    )
    _, _, terminated, _, info = env.step(stop)
    assert terminated and info["termination_reason"] == "jackknife"
    env.close()

    timeout = TrailerDockingEnv(
        action_mode="teleop", task_settings=DockingTaskSettings(max_episode_steps=1)
    )
    timeout.reset()
    _, _, terminated, truncated, info = timeout.step(stop)
    assert not terminated and truncated and info["termination_reason"] == "time_limit"
    timeout.close()


def test_invalid_actions_are_rejected_without_advancing() -> None:
    env = TrailerDockingEnv()
    env.reset()
    before = env.state.to_dict()
    for action in (
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([2.0], dtype=np.float32),
        np.array([np.nan], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            env.step(action)
        assert env.state.to_dict() == before
    env.close()


@pytest.mark.parametrize("variant", ["short", "nominal", "long"])
def test_all_trailer_variants_support_rollouts(variant: str) -> None:
    env = TrailerDockingEnv(trailer_variant=variant)
    observation, _ = env.reset(seed=5)
    for _ in range(50):
        observation, _, terminated, truncated, _ = env.step(
            np.array([0.25], dtype=np.float32)
        )
        assert env.observation_space.contains(observation)
        if terminated or truncated:
            break
    assert env.state.simulation_time > 0.0
    env.close()


def test_long_random_rollouts_remain_finite_and_space_compliant() -> None:
    env = TrailerDockingEnv(task_settings=DockingTaskSettings(max_episode_steps=200))
    observation, _ = env.reset(seed=123, options={"randomize": True})
    random = np.random.default_rng(123)
    steps = 0
    for _ in range(1_000):
        action = random.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
        observation, reward, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)
        steps += 1
        if terminated or truncated:
            observation, _ = env.reset(options={"randomize": True})
    assert steps == 1_000
    env.close()


def test_default_straight_reverse_reaches_docking_success() -> None:
    env = TrailerDockingEnv(action_mode="teleop")
    env.reset(seed=0)
    reverse = np.array([0.0, -1.0], dtype=np.float32)
    info = {}
    for _ in range(env.settings.max_episode_steps):
        _, _, terminated, truncated, info = env.step(reverse)
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info["termination_reason"] == "success"
    assert not info["collision"]
    env.close()


def test_rgb_array_render_returns_image() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    env = TrailerDockingEnv(render_mode="rgb_array")
    env.set_controller_label("LQR TRAJECTORY TRACKER")
    env.reset()
    image = env.render()
    assert image is not None
    assert image.dtype == np.uint8
    assert image.ndim == 3 and image.shape[2] == 3
    assert "AUTONOMOUS CONTROLLER: LQR TRAJECTORY TRACKER" in (
        env.figure.axes[0].get_title()
    )
    env.close()
