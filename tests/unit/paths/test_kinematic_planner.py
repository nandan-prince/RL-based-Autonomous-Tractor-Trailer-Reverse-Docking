"""Kinematic forward/reverse route planner and directed reference paths."""

from __future__ import annotations

from math import cos, hypot, pi, sin

import pytest

from trailer_docking.core.config import (
    load_dock_configuration,
    load_vehicle_configuration,
)
from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import Point2D, VehicleCommand, wrap_angle
from trailer_docking.evaluation.scenarios import assembled_start
from trailer_docking.paths import kinematic_planner as planner
from trailer_docking.paths.kinematic_planner import (
    FORWARD,
    REVERSE,
    KinematicPlanningError,
    _Model,
    cached_kinematic_route,
    plan_kinematic_route,
    route_contacts,
    route_states,
)
from trailer_docking.paths.planners import plan_reference
from trailer_docking.paths.reference import ReferencePath, ReferencePathError
from trailer_docking.paths.tracking import tracking_state
from trailer_docking.simulators.kinematic import KinematicSimulator

VEHICLE = load_vehicle_configuration("configs/vehicles/full_size_semitrailer_v1.yaml")
DOCK = load_dock_configuration("configs/environments/service_center_dock_v1.yaml")
GEOMETRY = VEHICLE.geometry
BAY = DOCK.geometry
YARD = (Bounds1D(0.0, 100.0), Bounds1D(-100.0, 100.0))
LIMITS = {
    "limits_steering": VEHICLE.limits.steering_angle_abs_max,
    "limits_articulation": VEHICLE.limits.articulation_soft_abs_max,
}
BOXES = (Obstacle(32.0, 6.0, 6.0, 3.0), Obstacle(40.0, -8.0, 3.0, 12.0))


def _state(x: float, y: float, yaw: float = 0.0, articulation: float = 0.0):
    pose, trailer_yaw = assembled_start(GEOMETRY, Point2D(x, y), yaw, articulation)
    return GEOMETRY.assembled_state(pose, trailer_yaw)


def _plan(state, obstacles=()):
    return plan_kinematic_route(GEOMETRY, BAY, state, obstacles, bounds=YARD, **LIMITS)


def test_planner_model_matches_the_simulator_equations() -> None:
    """One metre of constant-steer driving agrees with the RK4 plant."""

    model = _Model(GEOMETRY)
    simulator = KinematicSimulator(VEHICLE)
    start = _state(40.0, 3.0, 0.2, 0.1)
    state = simulator.reset(
        start.tractor_pose, start.trailer_pose.yaw, steering_angle=0.2
    )
    pose = (
        state.tractor_pose.x,
        state.tractor_pose.y,
        state.tractor_pose.yaw,
        state.trailer_pose.yaw,
    )
    # Drive the planner model the arc length the simulated tractor covers.
    length = 0.0
    for _ in range(40):
        after = simulator.step(VehicleCommand(0.0, 1.0))
        length += hypot(
            after.tractor_pose.x - state.tractor_pose.x,
            after.tractor_pose.y - state.tractor_pose.y,
        )
        state = after
    steps = 200
    for _ in range(steps):
        pose = model.advance(*pose, 0.2, length / steps)
    assert pose[0] == pytest.approx(state.tractor_pose.x, abs=0.02)
    assert pose[1] == pytest.approx(state.tractor_pose.y, abs=0.02)
    assert wrap_angle(pose[2] - state.tractor_pose.yaw) == pytest.approx(0, abs=0.005)
    assert wrap_angle(pose[3] - state.trailer_pose.yaw) == pytest.approx(0, abs=0.005)


def test_straight_start_gets_a_straight_reverse_route() -> None:
    route = _plan(_state(40.0, 0.0))
    assert route.gear_changes == 0
    assert route.forward_length == 0.0
    assert set(route.path.directions) == {REVERSE}
    assert route.path.points[0] == BAY.target_position
    assert all(abs(point.y) < 1e-6 for point in route.path.points)


@pytest.mark.parametrize(
    ("start", "obstacles"),
    [
        ((45.0, 5.0, 0.0), ()),
        ((50.0, 12.0, 0.1), ()),
        ((40.0, 20.0, pi / 2), ()),
        ((50.0, 12.0, 0.1), BOXES),
        ((40.0, 25.0, pi / 2), BOXES),
    ],
)
def test_route_is_feasible_clear_and_reaches_the_start(start, obstacles) -> None:
    state = _state(*start)
    route = _plan(state, obstacles)
    path = route.path
    assert path.points[0] == BAY.target_position
    assert len(path.directions) == len(path.points) - 1
    # The last leg into the bay is the straight centreline, in reverse.
    assert path.directions[0] == REVERSE
    assert path.points[1].y == pytest.approx(BAY.target_position.y)
    # Exact footprints never touch a wall or an obstacle.
    assert route_contacts(route, GEOMETRY, BAY, obstacles) == set()
    states = route_states(route, GEOMETRY)
    soft = VEHICLE.limits.articulation_soft_abs_max
    assert max(abs(item.articulation_angle) for item in states) <= soft
    for item in states:
        for corner in (
            *GEOMETRY.tractor.footprint(item.tractor_pose),
            *GEOMETRY.trailer.footprint(item.trailer_pose),
        ):
            assert YARD[0].minimum <= corner.x <= YARD[0].maximum
    # The route ends on the start vehicle's axis, near its heading.
    end = states[-1]
    assert abs(wrap_angle(end.trailer_pose.yaw - state.trailer_pose.yaw)) <= 0.21
    tail = GEOMETRY.trailer.rear_face(state.trailer_pose)
    dx, dy = path.points[-1].x - tail.x, path.points[-1].y - tail.y
    yaw = state.trailer_pose.yaw
    assert abs(-dx * sin(yaw) + dy * cos(yaw)) <= 0.08 * 9.0 + 1e-6
    assert route.forward_length + route.reverse_length == pytest.approx(path.length)


def test_tight_start_uses_a_forward_segment() -> None:
    route = _plan(_state(40.0, 20.0, pi / 2))
    assert route.gear_changes >= 1
    assert route.forward_length > 0.0
    assert FORWARD in route.path.directions


def test_blocked_dock_and_blocked_start_are_reported() -> None:
    with pytest.raises(KinematicPlanningError, match="front of the dock"):
        _plan(_state(60.0, 0.0), (Obstacle(26.0, 0.0, 4.0, 6.0),))
    with pytest.raises(KinematicPlanningError, match="start pose"):
        _plan(_state(60.0, 0.0), (Obstacle(66.0, 1.5, 2.0, 0.5),))


def test_search_budget_failure_is_an_error() -> None:
    settings = planner.PlannerSettings(max_expansions=5)
    with pytest.raises(KinematicPlanningError, match="no feasible route"):
        plan_kinematic_route(
            GEOMETRY,
            BAY,
            _state(50.0, 12.0, 0.1),
            bounds=YARD,
            settings=settings,
            **LIMITS,
        )
    with pytest.raises(ValueError):
        planner.PlannerSettings(steering_fraction=0.0)
    with pytest.raises(ValueError):
        planner.PlannerSettings(substeps=0)
    with pytest.raises(ValueError):
        planner.PlannerSettings(articulation_fraction=1.5)


def test_cache_returns_the_same_route_and_counts_hits(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(planner.ROUTE_CACHE_ENVIRONMENT, str(tmp_path))
    planner.clear_route_cache()
    before = planner.STATISTICS.cache_hits
    first = cached_kinematic_route(
        GEOMETRY, BAY, _state(45.0, 5.0), bounds=YARD, **LIMITS
    )
    # A start in the same snapping cell shares the route.
    second = cached_kinematic_route(
        GEOMETRY, BAY, _state(45.2, 5.1, 0.02), bounds=YARD, **LIMITS
    )
    assert second == first
    assert planner.STATISTICS.cache_hits == before + 1
    # The route survives on disk and is read back by a fresh process state.
    for cache in planner._CACHES.values():
        cache._unsaved = 1
        cache.save()
    assert list(tmp_path.glob("routes-*.json"))
    planner.clear_route_cache()
    third = cached_kinematic_route(
        GEOMETRY, BAY, _state(45.0, 5.0), bounds=YARD, **LIMITS
    )
    assert third == first
    assert planner.STATISTICS.cache_hits == before + 2
    planner.clear_route_cache()


def test_registered_planner_falls_back_when_no_route_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner.clear_route_cache()

    def fail(*_args, **_kwargs):
        raise KinematicPlanningError("forced")

    monkeypatch.setattr("trailer_docking.paths.planners.cached_kinematic_route", fail)
    path = plan_reference(
        "hybrid_astar", GEOMETRY, BAY, _state(45.0, 5.0), limits=VEHICLE.limits
    )
    assert path.directions == ()  # the geometric fallback has no directions
    assert path.points[0] == BAY.target_position


def test_directed_path_headings_cusps_and_windowed_projection() -> None:
    # Reverse along +x from the goal, then a forward leg that doubles back
    # above it: the vehicle drives forward (toward -x... then reverses in).
    path = ReferencePath(
        (Point2D(0, 0), Point2D(10, 0), Point2D(20, 2), Point2D(30, 2)),
        (REVERSE, FORWARD, FORWARD),
    )
    assert path.sample(5.0).heading == pytest.approx(0.0)
    assert path.sample(5.0).direction == REVERSE
    assert abs(path.sample(25.0).heading) == pytest.approx(pi)
    assert path.sample(25.0).direction == FORWARD
    assert path.cusp_progresses == (10.0,)
    assert path.distance_to_cusp(25.0) == pytest.approx(15.0)
    assert path.distance_to_cusp(4.0) is None
    # Left of a forward-driving vehicle heading -x is -y.
    forward = path.nearest(Point2D(25.0, 1.0))
    assert forward.signed_lateral_error == pytest.approx(1.0)
    reverse = path.nearest(Point2D(5.0, 1.0))
    assert reverse.signed_lateral_error == pytest.approx(1.0)
    with pytest.raises(ReferencePathError, match="one entry per path segment"):
        ReferencePath((Point2D(0, 0), Point2D(1, 0)), (REVERSE, FORWARD))
    with pytest.raises(ReferencePathError, match="-1 or \\+1"):
        ReferencePath((Point2D(0, 0), Point2D(1, 0)), (0,))
    with pytest.raises(ReferencePathError, match="window must be positive"):
        path.nearest(Point2D(0, 0), near_progress=1.0, window=0.0)

    # A route that crosses back over itself: the window keeps the projection
    # on the leg the vehicle is on.
    loop = ReferencePath(
        (Point2D(0, 0), Point2D(10, 0), Point2D(10, 1), Point2D(0, 1)),
        (REVERSE, REVERSE, FORWARD),
    )
    query = Point2D(2.0, 0.6)
    assert loop.nearest(query).sample.progress > 11.0
    near = loop.nearest(query, near_progress=2.0, window=3.0)
    assert near.sample.progress == pytest.approx(2.0)
    state = _state(40.0, 0.0)
    tracked = tracking_state(state, loop, query, (0.5,), near_progress=2.0, window=3.0)
    assert tracked.direction == REVERSE
    assert tracked.distance_to_cusp is None
    far = tracking_state(state, loop, query, (0.5,))
    assert far.direction == FORWARD
    assert far.distance_to_cusp == pytest.approx(far.progress - 11.0)
