"""The manoeuvre task variant: speed authority, sensing, layouts, rewards."""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trailer_docking.controllers.base import (
    ControllerError,
    validate_controller_action,
)
from trailer_docking.core.config import (
    ConfigurationError,
    load_docking_task_configuration,
)
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import Point2D
from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_episode
from trailer_docking.evaluation.scenarios import Scenario, StartDistribution
from trailer_docking.paths import ReferencePath
from trailer_docking.training.bundle import _action_size, _observation_size
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.evaluate import run_docking_test

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "configs" / "scenarios" / "yard_maneuver_train_c_v1.yaml"
HELD_OUT = ROOT / "configs" / "scenarios" / "yard_maneuver_heldout_c_v1.yaml"
ALIGNED = StartDistribution((15, 15), (0, 0), (0, 0), (0, 0))


@pytest.fixture(scope="module")
def yard() -> Scenario:
    return Scenario.load(TRAIN)


def test_scenario_files_load_and_keep_training_and_held_out_layouts_apart() -> None:
    for variant in "abcd":
        train = Scenario.load(str(TRAIN).replace("_c_", f"_{variant}_"))
        held = Scenario.load(str(HELD_OUT).replace("_c_", f"_{variant}_"))
        assert train.action_mode == held.action_mode == "maneuver"
        assert train.planner == held.planner == "hybrid_astar"
        occupied = {layout for layout in train.obstacle_layouts if layout}
        assert occupied.isdisjoint(held.obstacle_layouts)
        assert train.build().task.clearance_rays == 8


def test_action_mode_and_layouts_round_trip_without_touching_old_fingerprints(
    yard: Scenario,
) -> None:
    assert "action_mode" not in Scenario().to_dict()
    assert "obstacle_layouts" not in Scenario().to_dict()
    again = Scenario.from_dict(yard.to_dict())
    assert again == yard and again.fingerprint == yard.fingerprint
    assert replace(yard, action_mode="fixed_reverse").fingerprint != yard.fingerprint
    with pytest.raises(ConfigurationError, match="action_mode"):
        Scenario(action_mode="teleop").build()
    box = Obstacle(20.0, 8.0, 1.0, 1.0)
    with pytest.raises(ConfigurationError, match="not both"):
        Scenario(obstacles=(box,), obstacle_layouts=((box,),)).build()
    with pytest.raises(ConfigurationError, match="Obstacle objects"):
        Scenario(obstacle_layouts=(("box",),)).build()  # type: ignore[arg-type]
    # A layout that blocks the dock target is rejected like a fixed obstacle.
    with pytest.raises(ConfigurationError):
        Scenario(obstacle_layouts=((Obstacle(0.5, 0.0, 1.0, 1.0),),)).build()


def test_observation_and_action_sizes_follow_the_task(yard: Scenario) -> None:
    env = ScenarioDockingEnv(yard)
    try:
        observation, info = env.reset(seed=3)
        assert env.action_space.shape == (2,)
        assert observation.shape == env.observation_space.shape == (39,)
        assert _observation_size(yard) == 39 and _action_size(yard) == 2
        assert np.max(np.abs(observation)) <= 1.0
        names = env.task_env.observation_builder.names
        assert "route_direction" in names and "distance_to_cusp" in names
        assert names[-1] == "trailer_range_7"
        assert info["route_has_directions"] is True
        assert info["route_direction"] in (-1, 1)
    finally:
        env.close()
    assert _observation_size(Scenario()) == 21 and _action_size(Scenario()) == 1


def test_each_episode_draws_one_layout_reproducibly(yard: Scenario) -> None:
    env = ScenarioDockingEnv(yard)
    try:
        seen = set()
        for seed in range(12):
            _, info = env.reset(seed=seed)
            index = info["obstacle_layout"]
            assert env.task_env.obstacles == yard.obstacle_layouts[index]
            seen.add(index)
            _, again = env.reset(seed=seed)
            assert again["obstacle_layout"] == index
        assert len(seen) > 2
    finally:
        env.close()


def test_resolved_episode_freezes_layout_and_route_directions(yard: Scenario) -> None:
    episode = resolve_episode(yard, 5)
    assert episode.obstacle_layout is not None
    path = episode.reference_path
    assert len(path.directions) == len(path.points) - 1
    restored = ResolvedEpisode.from_dict(episode.to_dict())
    assert restored == episode
    env = ScenarioDockingEnv(yard)
    try:
        _, info = env.reset(seed=5, options={"resolved_episode": episode})
        assert info["obstacle_layout"] == episode.obstacle_layout
        assert env.reference_path.directions == path.directions
    finally:
        env.close()
    # Fixed-reverse scenarios keep the legacy serialized form.
    legacy = resolve_episode(Scenario(), 5).to_dict()
    assert "obstacle_layout" not in legacy and "reference_directions" not in legacy


def test_speed_action_drives_both_ways_within_the_plant_limits(yard: Scenario) -> None:
    env = ScenarioDockingEnv(replace(yard, start=ALIGNED, obstacle_layouts=()))
    try:
        env.reset(seed=0)
        limits = env.built.vehicle.limits
        for _ in range(60):
            env.step(np.array([0.0, -1.0], np.float32))
        reverse = env.state.longitudinal_speed
        assert -limits.reverse_speed_abs_max - 1e-9 <= reverse < -0.5
        env.reset(seed=0)
        speeds = []
        for _ in range(60):
            *_, info = env.step(np.array([0.0, 1.0], np.float32))
            speeds.append(env.state.longitudinal_speed)
        assert 0.5 < speeds[-1] <= limits.forward_speed_max + 1e-9
        # Acceleration is limited: the vehicle does not jump to speed.
        assert speeds[0] < 0.5 * speeds[-1]
        # The route here is a reverse leg, so driving forward is against it.
        assert info["route_direction"] == -1
        assert info["reward_terms"]["wrong_direction"] < 0.0
    finally:
        env.close()


def test_optional_reward_terms_appear_only_when_weighted(yard: Scenario) -> None:
    box = Obstacle(37.0, 2.77, 2.0, 1.0)  # 1 m beside the trailer
    scenario = replace(yard, start=ALIGNED, obstacle_layouts=((box,),))
    env = ScenarioDockingEnv(scenario)
    try:
        _, info = env.reset(seed=0)
        assert 0.0 < info["obstacle_clearance"] < 1.5
        *_, info = env.step(np.array([0.0, -1.0], np.float32))
        terms = info["reward_terms"]
        assert terms["clearance"] < 0.0  # inside the 1.5 m safe distance
        assert terms["articulation_soft"] == 0.0
        assert terms["speed_change"] < 0.0  # command went from 0 to -1
        *_, info = env.step(np.array([0.0, -1.0], np.float32))
        assert info["reward_terms"]["speed_change"] == 0.0
        assert sum(info["reward_terms"].values()) == pytest.approx(
            env.task_env._last_reward
        )
    finally:
        env.close()

    baseline = ScenarioDockingEnv(
        replace(scenario, task_path=Path(str(yard.task_path).replace("_c_", "_a_")))
    )
    try:
        baseline.reset(seed=0)
        *_, info = baseline.step(np.array([0.0, -1.0], np.float32))
        assert not {"clearance", "articulation_soft", "wrong_direction"} & set(
            info["reward_terms"]
        )
    finally:
        baseline.close()


def test_obstacle_reset_option_replaces_the_layout() -> None:
    from trailer_docking.environments import TrailerDockingEnv

    env = TrailerDockingEnv()
    try:
        box = Obstacle(8.0, 4.0, 1.0, 1.0)
        env.reset(seed=0, options={"obstacles": (box,)})
        assert env.obstacles == (box,)
        env.reset(seed=0, options={"obstacles": ()})
        assert env.obstacles == ()
        with pytest.raises(ValueError, match="Obstacle objects"):
            env.reset(seed=0, options={"obstacles": ("box",)})
    finally:
        env.close()


def test_task_file_optional_fields_load_and_validate(tmp_path: Path) -> None:
    source = ROOT / "configs" / "environments" / "service_center_maneuver_c_v1.yaml"
    task = load_docking_task_configuration(source)
    assert task.clearance_rays == 8 and task.clearance_range == 15.0
    assert task.reward_clearance == 1.0 and task.clearance_safe_distance == 1.5
    assert task.reward_articulation_soft == 2.0
    assert task.reward_wrong_direction == 0.2 and task.reward_speed_change == 0.05
    broken = tmp_path / "task.yaml"
    broken.write_text(
        source.read_text(encoding="utf-8").replace(
            "clearance_rays: 8", "clearance_rays: -1"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_docking_task_configuration(broken)


def test_directed_path_reports_gear_cusps_and_headings() -> None:
    points = (Point2D(0, 0), Point2D(10, 0), Point2D(10, 5))
    path = ReferencePath(points, directions=(-1, 1))
    assert path.cusp_progresses == (10.0,)
    # The vehicle drives toward lower progress, so the cusp at 10 lies ahead
    # of progress 12 and behind progress 4.
    assert path.distance_to_cusp(12.0) == pytest.approx(2.0)
    assert path.distance_to_cusp(4.0) is None
    assert path.sample(5.0).direction == -1 and path.sample(12.0).direction == 1
    # Progress decreases as the vehicle drives.  On a reverse segment the
    # body points along increasing progress; on a forward one, against it.
    assert path.sample(5.0).heading == pytest.approx(0.0)
    assert path.sample(12.0).heading == pytest.approx(-np.pi / 2.0)
    assert ReferencePath(points).cusp_progresses == ()
    for bad in ((-1,), (-1, 0)):
        with pytest.raises(ValueError):
            ReferencePath(points, directions=bad)
    # A windowed projection stays on the leg the vehicle is driving even when
    # another leg passes closer.
    loop = ReferencePath(
        (Point2D(0, 0), Point2D(10, 0), Point2D(10, 1), Point2D(0, 1)),
        directions=(-1, 1, 1),
    )
    free = loop.nearest(Point2D(2.0, 0.9))
    held = loop.nearest(Point2D(2.0, 0.9), near_progress=2.0, window=3.0)
    assert free.sample.progress > 15.0
    assert held.sample.progress == pytest.approx(2.0)


def test_evaluation_validates_the_action_size_of_the_task(yard: Scenario) -> None:
    assert validate_controller_action(np.zeros(2, np.float32), 2).shape == (2,)
    with pytest.raises(ControllerError, match="driving speed"):
        validate_controller_action(np.zeros(1, np.float32), 2)
    with pytest.raises(ControllerError, match="2 finite"):
        validate_controller_action(np.zeros(3, np.float32), 2)

    def reverse(observation: np.ndarray) -> np.ndarray:
        return np.array([0.0, -1.0], np.float32)

    scenario = replace(yard, start=ALIGNED, obstacle_layouts=())
    (result,) = run_docking_test(scenario, reverse, max_episode_steps=None)
    assert result.success and result.outcome == "success"
    # A steering-only policy cannot be run on the two-action task.
    with pytest.raises(ControllerError):
        run_docking_test(scenario, lambda _: np.zeros(1, np.float32))


def test_lateral_penalty_can_be_bounded(yard: Scenario, tmp_path: Path) -> None:
    """With a saturation the lateral term stops growing with the excursion."""

    source = ROOT / "configs" / "environments" / "service_center_maneuver_e_v1.yaml"
    assert load_docking_task_configuration(source).lateral_error_saturation == 1.0
    tight = tmp_path / "task.yaml"
    tight.write_text(
        source.read_text(encoding="utf-8").replace(
            "lateral_error_saturation: 1.0", "lateral_error_saturation: 0.1"
        ),
        encoding="utf-8",
    )

    def worst_lateral(task_path: Path) -> float:
        scenario = replace(
            yard, task_path=task_path, start=ALIGNED, obstacle_layouts=()
        )
        env = ScenarioDockingEnv(scenario)
        try:
            env.reset(seed=0)
            worst = 0.0
            for _ in range(400):
                # Steer hard while reversing: the trailer leaves the route.
                *_, terminated, truncated, info = env.step(
                    np.array([1.0, -1.0], np.float32)
                )
                worst = min(worst, info["reward_terms"]["lateral"])
                if terminated or truncated:
                    break
            assert abs(env.task_env.tracking.lateral_error) > 1.0
            return worst
        finally:
            env.close()

    weight = load_docking_task_configuration(tight).reward_lateral_error
    assert worst_lateral(tight) == pytest.approx(-weight * 0.1**2)
    assert worst_lateral(source) < 2.0 * worst_lateral(tight)


def test_projection_can_exclude_the_finished_leg_at_a_cusp() -> None:
    # Forward along y = 0.4 toward the cusp at x = 0, then reverse along y = 0:
    # the two legs leave the cusp side by side.
    fold = ReferencePath(
        (Point2D(10, 0), Point2D(0, 0), Point2D(10, 0.4)), directions=(-1, 1)
    )
    point = Point2D(1.0, 0.3)  # closer to the finished forward leg
    free = fold.nearest(point, near_progress=10.0, window=5.0)
    assert free.sample.direction == 1 and free.sample.progress > 10.0
    held = fold.nearest(point, near_progress=10.0, window=5.0, max_progress=10.0)
    assert held.sample.direction == -1
    assert held.sample.progress == pytest.approx(9.0)
    at_cusp = fold.nearest(
        Point2D(0, 0), near_progress=10.0, window=5.0, max_progress=10.0
    )
    assert at_cusp.sample.direction == -1


def test_vehicle_is_committed_to_the_next_leg_after_a_gear_change(
    yard: Scenario,
) -> None:
    """Regression: the tracked position once fell back onto the finished leg,
    so the route's direction flipped forever and no gear change could be
    completed."""

    env = ScenarioDockingEnv(replace(yard, obstacle_layouts=((),)))
    try:
        seed = next(
            seed
            for seed in range(2000, 2040)
            if env.reset(seed=seed)[1]["route_has_directions"]
            and env.reference_path.cusp_progresses
            and env.task_env.tracking.direction == 1
        )
        env.reset(seed=seed)
        first_cusp = max(env.reference_path.cusp_progresses)
        directions = []
        for _ in range(250):
            direction = env.task_env.tracking.direction
            directions.append(direction)
            *_, terminated, truncated, _ = env.step(
                np.array([0.0, 0.6 * direction], np.float32)
            )
            if terminated or truncated:
                break
        flips = sum(a != b for a, b in itertools.pairwise(directions))
        assert flips == 1
        assert env.task_env.tracking.progress < first_cusp - 2.0
    finally:
        env.close()


def test_metric_observation_scales_resolve_small_errors(yard: Scenario) -> None:
    """Fixed scales keep docking-size errors visible on a long yard route."""

    variant_k = ROOT / "configs" / "environments" / "service_center_maneuver_k_v1.yaml"
    variant_e = ROOT / "configs" / "environments" / "service_center_maneuver_e_v1.yaml"
    task = load_docking_task_configuration(variant_k)
    assert task.observation_lateral_scale == 1.0
    assert task.observation_distance_scale == 10.0
    assert load_docking_task_configuration(variant_e).observation_lateral_scale == 0.0

    def first_observation(task_path: Path) -> tuple[np.ndarray, ScenarioDockingEnv]:
        scenario = replace(yard, task_path=task_path, obstacle_layouts=())
        env = ScenarioDockingEnv(scenario)
        observation, _ = env.reset(seed=3)
        return observation, env

    metric, metric_env = first_observation(variant_k)
    original, original_env = first_observation(variant_e)
    try:
        names = metric_env.task_env.observation_builder.names
        assert names == original_env.task_env.observation_builder.names
        tracking = metric_env.task_env.tracking
        lateral = names.index("lateral_error")
        assert metric[lateral] == pytest.approx(
            float(np.clip(tracking.lateral_error / 1.0, -1.0, 1.0)), abs=1e-6
        )
        # The nearest preview point is 2 m along the route: 0.2 on the 10 m
        # scale, against a few hundredths when divided by the route length.
        preview = np.hypot(
            metric[names.index("preview_0_x")], metric[names.index("preview_0_y")]
        )
        assert preview == pytest.approx(0.2, abs=0.02)
        assert abs(original[names.index("preview_0_x")]) < 0.1
        assert np.all(np.abs(metric) <= 1.0)
    finally:
        metric_env.close()
        original_env.close()


def test_stalled_episode_is_cut_short(yard: Scenario) -> None:
    """With a stall limit, standing still ends the episode as a time limit."""

    variant_k = ROOT / "configs" / "environments" / "service_center_maneuver_k_v1.yaml"
    assert load_docking_task_configuration(variant_k).stall_steps == 150
    assert yard.build().task.stall_steps == 0
    scenario = replace(yard, task_path=variant_k, start=ALIGNED, obstacle_layouts=())
    env = ScenarioDockingEnv(scenario)
    try:
        env.reset(seed=0)
        stand = np.zeros(2, np.float32)
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            *_, terminated, truncated, info = env.step(stand)
            steps += 1
        assert truncated and not terminated
        assert steps == 150
        assert info["termination_reason"] == "time_limit" and info["stalled"]

        # Driving along the route keeps the counter at zero.
        env.reset(seed=0)
        for _ in range(200):
            *_, terminated, truncated, info = env.step(
                np.array([0.0, -1.0], np.float32)
            )
            assert not truncated
            if terminated:
                break
    finally:
        env.close()


def test_progress_cannot_skip_ahead_to_the_leg_after_a_gear_change(
    yard: Scenario,
) -> None:
    """Regression: a vehicle driving fast toward a cusp was located on the
    leg after it several metres early, which paid progress for skipping the
    gear change and left the vehicle driving against the route."""

    env = ScenarioDockingEnv(replace(yard, obstacle_layouts=((),)))
    try:
        checked = 0
        for seed in range(2000, 2040):
            env.reset(seed=seed)
            if not env.reference_path.cusp_progresses:
                continue
            checked += 1
            previous = env.task_env.tracking.progress
            for _ in range(600):
                direction = float(env.task_env.tracking.direction)
                # Full speed along the route, without braking for the cusp.
                *_, terminated, truncated, _ = env.step(
                    np.array([0.0, direction], np.float32)
                )
                progress = env.task_env.tracking.progress
                # One step covers at most 0.2 m; committing to the next leg
                # at a cusp may add twice the 0.5 m cusp tolerance.
                assert previous - progress <= 1.3
                previous = progress
                if terminated or truncated:
                    break
            if checked == 4:
                break
        assert checked == 4
    finally:
        env.close()


def test_stall_penalty_is_charged_once_when_the_cut_off_fires(yard: Scenario) -> None:
    """Variant R charges the stall penalty on the step that ends the episode."""

    variant_r = ROOT / "configs" / "environments" / "service_center_maneuver_r_v1.yaml"
    assert load_docking_task_configuration(variant_r).reward_stall == 50.0
    assert yard.build().task.reward_stall == 0.0
    scenario = replace(yard, task_path=variant_r, start=ALIGNED, obstacle_layouts=())
    env = ScenarioDockingEnv(scenario)
    try:
        env.reset(seed=0)
        stand = np.zeros(2, np.float32)
        rewards = []
        truncated = False
        while not truncated:
            _, reward, terminated, truncated, info = env.step(stand)
            assert not terminated
            rewards.append(reward)
        assert info["stalled"]
        assert rewards[-1] == pytest.approx(rewards[-2] - 50.0)
        assert info["reward_terms"]["stall"] == -50.0
    finally:
        env.close()


def test_stall_and_planner_fallback_are_recorded_in_results(
    yard: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stall cut-off and a failed kinematic plan are visible in the results
    instead of being reported as an ordinary time limit on a planned route."""

    from trailer_docking.paths import planners
    from trailer_docking.paths.kinematic_planner import KinematicPlanningError
    from trailer_docking.training.evaluate import run_docking_test, summarize

    variant_k = ROOT / "configs" / "environments" / "service_center_maneuver_k_v1.yaml"
    scenario = replace(yard, task_path=variant_k, start=ALIGNED, obstacle_layouts=())

    def stand(observation: np.ndarray) -> np.ndarray:
        return np.zeros(2, np.float32)

    results = run_docking_test(scenario, stand, episodes=1, seed=0)
    assert results[0].outcome == "time_limit"
    assert results[0].stalled and not results[0].planner_fallback
    summary = summarize(results)
    assert summary["stalled_episodes"] == 1 and summary["planner_fallbacks"] == 0

    def no_route(*args: object, **kwargs: object) -> None:
        raise KinematicPlanningError("no feasible route")

    monkeypatch.setattr(planners, "cached_kinematic_route", no_route)
    env = ScenarioDockingEnv(scenario)
    try:
        _, info = env.reset(seed=1)
        assert info["planner"] == "hybrid_astar"
        assert info["planner_fallback"] is True
    finally:
        env.close()


def test_stall_cut_off_releases_the_dock_proximity_potential() -> None:
    """A stalled episode gives back the proximity potential exactly as an
    episode that reaches the step limit does."""

    from trailer_docking.environments.docking_env import TrailerDockingEnv

    base = replace(
        load_docking_task_configuration(
            ROOT / "configs" / "environments" / "gymnasium_docking_v2.yaml"
        ),
        reward_dock_proximity=5.0,
        dock_proximity_radius_m=50.0,
    )
    totals = {}
    for label, settings in (
        ("stall", replace(base, stall_steps=10)),
        ("limit", replace(base, max_episode_steps=10)),
    ):
        env = TrailerDockingEnv(task_settings=settings, action_mode="maneuver")
        try:
            env.reset(seed=0)
            initial = env._previous_dock_proximity
            total = 0.0
            truncated = False
            while not truncated:
                *_, terminated, truncated, info = env.step(np.zeros(2, np.float32))
                assert not terminated
                total += info["reward_terms"]["dock_proximity"]
            assert info.get("stalled", False) is (label == "stall")
            assert initial > 0.0
            totals[label] = total + initial
        finally:
            env.close()
    assert totals["stall"] == pytest.approx(0.0, abs=1e-9)
    assert totals["limit"] == pytest.approx(0.0, abs=1e-9)


def test_measurement_noise_reaches_every_method_but_not_the_task(
    yard: Scenario,
) -> None:
    """Controllers and the policy observation see the same noisy rigid state;
    task events, metrics and the true state are untouched."""

    from trailer_docking.evaluation.scenarios import DomainRandomization

    clean = replace(yard, start=ALIGNED, obstacle_layouts=())
    assert "measurement_noise" not in clean.randomization.to_dict()
    assert DomainRandomization(measurement_noise=(0, 0, 0)).measurement_noise is None
    with pytest.raises(ConfigurationError, match="measurement_noise"):
        DomainRandomization(measurement_noise=(0.1, -0.1, 0.0))
    noisy = replace(
        clean, randomization=DomainRandomization(measurement_noise=(0.1, 0.02, 0.02))
    )
    assert Scenario.from_dict(noisy.to_dict()) == noisy
    assert noisy.fingerprint != clean.fingerprint

    def rollout(scenario: Scenario) -> list[tuple[np.ndarray, object, object]]:
        env = ScenarioDockingEnv(scenario)
        try:
            observation, _ = env.reset(seed=3)
            seen = [(observation, env.state, env.task_env.measured_state)]
            for _ in range(5):
                observation, *_ = env.step(np.array([0.2, -1.0], np.float32))
                seen.append((observation, env.state, env.task_env.measured_state))
            return seen
        finally:
            env.close()

    plain, first, second = rollout(clean), rollout(noisy), rollout(noisy)
    vehicle = clean.build().vehicle
    for (clean_obs, clean_true, clean_seen), (obs, true, seen), (obs2, _, _) in zip(
        plain, first, second, strict=True
    ):
        # Without noise the controller is handed the true state itself.
        assert clean_seen is clean_true
        # The plant does not depend on what is measured.
        assert true == clean_true
        assert seen != true
        assert abs(seen.tractor_pose.x - true.tractor_pose.x) < 1.0
        assert seen.longitudinal_speed == true.longitudinal_speed
        # The measured state is a rigid vehicle: the trailer hangs off the hitch.
        axle = seen.trailer_pose
        hitch = seen.hitch_position
        assert np.hypot(hitch.x - axle.x, hitch.y - axle.y) == pytest.approx(
            vehicle.trailer.hitch_to_axle
        )
        assert not np.array_equal(obs, clean_obs)
        # The same seed gives the same noise.
        np.testing.assert_array_equal(obs, obs2)

    from trailer_docking.training import methods

    contexts = []
    factory = methods.lqr_controller_factory()

    def spying(env: ScenarioDockingEnv):  # type: ignore[no-untyped-def]
        controller = factory(env)
        act = controller.act

        def record(context):  # type: ignore[no-untyped-def]
            contexts.append((context.state, env.state))
            return act(context)

        controller.act = record  # type: ignore[method-assign]
        return controller

    run_docking_test(
        noisy, None, controller_factory=spying, episodes=1, max_episode_steps=3
    )
    assert contexts and all(seen != true for seen, true in contexts)


def test_measurement_filter_reduces_the_error_of_the_noisy_state(
    yard: Scenario,
) -> None:
    """The fixed-gain observer tracks the true state more closely than the raw
    measurement it is fed, and is off unless a gain is set."""

    from trailer_docking.evaluation.scenarios import DomainRandomization

    def position_errors(gain: float) -> list[float]:
        scenario = replace(
            yard,
            start=ALIGNED,
            obstacle_layouts=(),
            randomization=DomainRandomization(
                measurement_noise=(0.2, 0.02, 0.02), measurement_filter_gain=gain
            ),
        )
        env = ScenarioDockingEnv(scenario)
        try:
            env.reset(seed=5)
            errors = []
            for _ in range(60):
                env.step(np.array([0.3, -1.0], np.float32))
                seen, true = env.task_env.measured_state, env.state
                errors.append(
                    float(
                        np.hypot(
                            seen.tractor_pose.x - true.tractor_pose.x,
                            seen.tractor_pose.y - true.tractor_pose.y,
                        )
                    )
                )
            return errors[20:]
        finally:
            env.close()

    raw, filtered = position_errors(0.0), position_errors(0.2)
    assert position_errors(1.0) == raw
    assert np.mean(filtered) < 0.6 * np.mean(raw)
    with pytest.raises(ConfigurationError, match="measurement_filter_gain"):
        DomainRandomization(measurement_filter_gain=1.5)
    assert "measurement_filter_gain" not in DomainRandomization().to_dict()


def test_measurement_noise_runs_on_the_mujoco_backend_at_full_steering_lock(
    yard: Scenario,
) -> None:
    """The simulated steering joint can read just past its limit; rebuilding
    the measured state must not reject that."""

    pytest.importorskip("mujoco")
    from trailer_docking.evaluation.scenarios import DomainRandomization

    scenario = replace(
        yard,
        start=ALIGNED,
        obstacle_layouts=(),
        randomization=DomainRandomization(
            measurement_noise=(0.05, 0.005, 0.005), measurement_filter_gain=0.3
        ),
    )
    env = ScenarioDockingEnv(scenario, backend="3d")
    try:
        env.reset(seed=1)
        for _ in range(30):
            _, _, terminated, truncated, _ = env.step(np.array([1.0, -1.0], np.float32))
            assert (
                env.task_env.measured_state.steering_angle == env.state.steering_angle
            )
            if terminated or truncated:
                break
    finally:
        env.close()


def test_approach_speed_penalty_applies_only_above_the_envelope(yard: Scenario) -> None:
    """Variant W penalizes speed above the envelope near the dock; variant P
    has no such term, and the success condition is the same in both."""

    variant_w = ROOT / "configs" / "environments" / "service_center_maneuver_w_v1.yaml"
    task = load_docking_task_configuration(variant_w)
    assert task.reward_approach_speed == 2.0
    assert yard.build().task.reward_approach_speed == 0.0
    with pytest.raises(ConfigurationError):
        replace(task, approach_speed_distance=0.0)
    with pytest.raises(ConfigurationError):
        replace(task, approach_speed_floor=-0.1)
    scenario = replace(yard, task_path=variant_w, start=ALIGNED, obstacle_layouts=())
    env = ScenarioDockingEnv(scenario)
    try:
        env.reset(seed=0)
        back = np.array([0.0, -1.0], np.float32)
        penalties, distances, speeds = [], [], []
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(back)
            penalties.append(info["reward_terms"]["approach_speed"])
            distances.append(
                float(
                    np.hypot(
                        info["docking_error_longitudinal"],
                        info["docking_error_lateral"],
                    )
                )
            )
            speeds.append(abs(env.state.longitudinal_speed))
        far = [p for p, d in zip(penalties, distances, strict=True) if d >= 4.0]
        assert far and all(p == 0.0 for p in far)
        near = [
            (p, d, s)
            for p, d, s in zip(penalties, distances, speeds, strict=True)
            if d < 3.0
        ]
        assert near
        limit = env.built.vehicle.limits.reverse_speed_abs_max
        for penalty, distance, speed in near:
            envelope = 0.3 + (limit - 0.3) * distance / 4.0
            assert penalty == pytest.approx(-2.0 * max(speed - envelope, 0.0) ** 2)
        assert min(p for p, _, _ in near) < -0.1
    finally:
        env.close()
