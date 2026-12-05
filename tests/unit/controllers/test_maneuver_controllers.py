"""Classical controllers on the manoeuvre task share its route and constants."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trailer_docking.controllers.base import (
    MANEUVER_APPROACH_SPEED,
    MANEUVER_CRUISE_FRACTION,
    leg_reference_speed,
    maneuver_action,
)
from trailer_docking.controllers.configuration import (
    DEFAULT_CONTROLLER_CONFIG_PATH,
    MANEUVER_CONTROLLER_CONFIG_PATH,
    ControllerConfigurations,
    default_controller_config_path,
)
from trailer_docking.controllers.lqr import (
    ManeuverLQRController,
    TrajectoryLQRController,
)
from trailer_docking.controllers.lqr import (
    make_docking_controller as make_lqr,
)
from trailer_docking.evaluation.episodes import resolve_episodes
from trailer_docking.evaluation.scenarios import Scenario, StartDistribution
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.training.methods import (
    lqr_controller_factory,
    nmpc_controller_factory,
)

ROOT = Path(__file__).resolve().parents[3]
YARD = Scenario.load(ROOT / "configs" / "scenarios" / "yard_maneuver_train_e_v1.yaml")
ALIGNED = replace(
    YARD,
    start=StartDistribution((15, 15), (0.5, 0.5), (0, 0), (0, 0)),
    obstacle_layouts=(),
)


def test_speed_law_and_action_scaling_use_the_vehicle_limits() -> None:
    vehicle = YARD.build().vehicle
    limits = vehicle.limits
    assert leg_reference_speed(vehicle, -1, 50.0) == pytest.approx(
        -MANEUVER_CRUISE_FRACTION * limits.reverse_speed_abs_max
    )
    assert leg_reference_speed(vehicle, 1, 50.0) == pytest.approx(
        MANEUVER_CRUISE_FRACTION * limits.forward_speed_max
    )
    # It slows toward the end of a leg, never stalls short, and stops there.
    near = leg_reference_speed(vehicle, 1, 0.2)
    assert MANEUVER_APPROACH_SPEED <= near < leg_reference_speed(vehicle, 1, 50.0)
    assert leg_reference_speed(vehicle, -1, 1e-4) == -MANEUVER_APPROACH_SPEED
    assert leg_reference_speed(vehicle, 1, 0.0) == 0.0
    action = maneuver_action(vehicle, limits.steering_rate_abs_max / 2.0, -0.5)
    assert action.dtype == np.float32
    assert action == pytest.approx([0.5, -0.5 / limits.reverse_speed_abs_max])
    assert maneuver_action(vehicle, 99.0, 99.0) == pytest.approx([1.0, 1.0])
    assert maneuver_action(vehicle, 0.0, limits.forward_speed_max / 2.0)[
        1
    ] == pytest.approx(0.5)


def test_controller_settings_follow_the_task() -> None:
    assert default_controller_config_path(Scenario()) == DEFAULT_CONTROLLER_CONFIG_PATH
    assert default_controller_config_path(YARD) == MANEUVER_CONTROLLER_CONFIG_PATH
    baseline = ControllerConfigurations.load(DEFAULT_CONTROLLER_CONFIG_PATH)
    maneuver = ControllerConfigurations.load(MANEUVER_CONTROLLER_CONFIG_PATH)
    assert maneuver.specification_id == "maneuver-controllers-v1"
    # One deliberate difference: the NMPC horizon.
    assert maneuver.lqr == baseline.lqr
    assert maneuver.nmpc == replace(baseline.nmpc, horizon_steps=80)


def test_lqr_factory_picks_the_controller_for_the_action_mode() -> None:
    fixed = ScenarioDockingEnv(Scenario())
    yard = ScenarioDockingEnv(ALIGNED)
    try:
        fixed.reset(seed=0)
        yard.reset(seed=0)
        assert type(make_lqr(fixed)) is TrajectoryLQRController
        controller = make_lqr(yard)
        assert isinstance(controller, ManeuverLQRController)
        assert controller.name == "maneuver-lqr-v1"
        # Different error dynamics forward and in reverse give different gains.
        assert not np.allclose(controller.gain_for(1), controller.gain_for(-1))
        assert controller.gain_for(-1).shape == (1, 4)
    finally:
        fixed.close()
        yard.close()


def test_maneuver_lqr_docks_from_an_offset_start_on_the_shared_route() -> None:
    (episode,) = resolve_episodes(ALIGNED, episodes=1, seed=0)
    (result,) = run_docking_test(
        ALIGNED,
        None,
        controller_factory=lqr_controller_factory(),
        max_episode_steps=None,
        resolved_episodes=[episode],
    )
    assert result.success and result.controller == "maneuver-lqr-v1"
    # The route is part of the frozen episode, so every method gets this one.
    assert result.episode_fingerprint == episode.episode_fingerprint


def test_maneuver_nmpc_docks_through_a_gear_change() -> None:
    pytest.importorskip("casadi")
    from trailer_docking.controllers.nmpc import (
        MANEUVER_NMPC_CONFIGURATION,
        BasicNMPCController,
        ManeuverNMPCController,
        make_docking_controller,
    )

    maneuver = ControllerConfigurations.load(MANEUVER_CONTROLLER_CONFIG_PATH)
    assert maneuver.nmpc == MANEUVER_NMPC_CONFIGURATION

    fixed = ScenarioDockingEnv(Scenario())
    env = ScenarioDockingEnv(replace(YARD, obstacle_layouts=((),)))
    try:
        fixed.reset(seed=0)
        assert type(make_docking_controller(fixed)) is BasicNMPCController
        seed = next(
            seed
            for seed in range(2000, 2040)
            if env.reset(seed=seed)[1]["route_has_directions"]
            and env.reference_path.cusp_progresses
        )
        controller = make_docking_controller(env)
        assert isinstance(controller, ManeuverNMPCController)
        assert controller.configuration.horizon_steps == 80
    finally:
        fixed.close()
        env.close()
    (result,) = run_docking_test(
        replace(YARD, obstacle_layouts=((),)),
        None,
        controller_factory=nmpc_controller_factory(),
        seed=seed,
        max_episode_steps=None,
    )
    assert result.success and result.controller == "maneuver-nmpc-v1"
    assert result.solve_failures == 0
    limits = YARD.build().vehicle.limits
    assert result.max_abs_articulation < limits.articulation_hard_abs_max


def test_nmpc_trailer_yaw_stays_on_the_tractor_branch_across_pi() -> None:
    from types import SimpleNamespace

    from trailer_docking.controllers.nmpc import _continuous_trailer_yaw

    def context(tractor: float, trailer: float) -> SimpleNamespace:
        return SimpleNamespace(
            state=SimpleNamespace(
                tractor_pose=SimpleNamespace(yaw=tractor),
                trailer_pose=SimpleNamespace(yaw=trailer),
            )
        )

    # Nearly straight, but the two wrapped yaws straddle +/-pi.
    assert _continuous_trailer_yaw(context(3.12, -3.12)) == pytest.approx(
        3.12 + 0.0431853, abs=1e-6
    )
    assert _continuous_trailer_yaw(context(-3.12, 3.12)) == pytest.approx(
        -3.12 - 0.0431853, abs=1e-6
    )
    assert _continuous_trailer_yaw(context(0.4, 0.1)) == pytest.approx(0.1)


def test_maneuver_nmpc_plans_from_its_commanded_speed() -> None:
    """Regression: planning from the measured speed stalled on a plant whose
    drive lags the command (the MuJoCo velocity servo)."""

    pytest.importorskip("casadi")
    from types import SimpleNamespace

    from trailer_docking.controllers.base import ControllerContext
    from trailer_docking.controllers.nmpc import (
        ManeuverNMPCController,
        make_docking_controller,
    )

    env = ScenarioDockingEnv(replace(YARD, obstacle_layouts=((),)))
    try:
        observation, _ = env.reset(seed=2000)
        controller = make_docking_controller(env)
        assert isinstance(controller, ManeuverNMPCController)
        controller.reset()
        # The same standing state twice: a plant that has not responded yet.
        context = ControllerContext(
            observation=np.asarray(observation, dtype=np.float32),
            state=env.state,
            path=env.reference_path,
            tracking=env.task_env.tracking,
            vehicle=env.built.vehicle,
            step_index=0,
        )
        first = controller.act(context)
        second = controller.act(context)
        assert abs(first[1]) > 0.0
        assert abs(second[1]) > 1.5 * abs(first[1])

        def fail() -> None:
            raise RuntimeError("solver failed")

        controller._optimizer = SimpleNamespace(
            set_value=lambda *args: None,
            set_initial=lambda *args: None,
            solve=fail,
        )
        stop = controller.act(context)
        assert stop[1] == 0.0 and controller.solve_failures == 1
        # A commanded stop is not a plan: the next step starts from the
        # measured speed again.
        assert controller._commanded_speed is None
    finally:
        env.close()
