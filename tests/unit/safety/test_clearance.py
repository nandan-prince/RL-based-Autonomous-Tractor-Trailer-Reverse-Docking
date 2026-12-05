"""Body-to-obstacle clearance and the ground-truth range fan."""

from __future__ import annotations

from math import inf, pi

import pytest

from trailer_docking.core.state import Point2D, Pose2D
from trailer_docking.safety.clearance import RangeSensor, body_clearance, polygon_gap


def _box(x0: float, y0: float, x1: float, y1: float) -> tuple[Point2D, ...]:
    return (Point2D(x0, y0), Point2D(x1, y0), Point2D(x1, y1), Point2D(x0, y1))


def test_polygon_gap_measures_edges_corners_and_overlap() -> None:
    unit = _box(0.0, 0.0, 1.0, 1.0)
    assert polygon_gap(unit, _box(3.0, 0.0, 4.0, 1.0)) == pytest.approx(2.0)
    assert polygon_gap(unit, _box(4.0, 5.0, 5.0, 6.0)) == pytest.approx(5.0)
    assert polygon_gap(unit, _box(0.5, 0.5, 2.0, 2.0)) == 0.0
    # One polygon entirely inside the other also counts as contact.
    assert polygon_gap(_box(-5.0, -5.0, 5.0, 5.0), unit) == 0.0


def test_body_clearance_is_the_smallest_gap_of_either_body(vehicle_config) -> None:
    geometry = vehicle_config.geometry
    state = geometry.assembled_state(Pose2D(20.0, 0.0, 0.0), 0.0)
    assert body_clearance(state, geometry, ()) == inf

    trailer = geometry.trailer.footprint(state.trailer_pose)
    side = max(point.y for point in trailer)
    rear = min(point.x for point in trailer)
    beside = _box(rear, side + 0.75, rear + 1.0, side + 2.0)
    far = _box(rear, side + 9.0, rear + 1.0, side + 10.0)
    assert body_clearance(state, geometry, (far, beside)) == pytest.approx(0.75)
    touching = _box(rear - 1.0, -0.1, rear + 0.2, 0.1)
    assert body_clearance(state, geometry, (touching,)) == 0.0


def test_range_sensor_reads_free_distance_beyond_the_body(vehicle_config) -> None:
    geometry = vehicle_config.geometry
    state = geometry.assembled_state(Pose2D(20.0, 0.0, 0.0), 0.0)
    tractor = geometry.tractor.footprint(state.tractor_pose)
    front = max(point.x for point in tractor)
    left = max(point.y for point in tractor)
    walls = (
        _box(front + 2.0, -5.0, front + 3.0, 5.0),  # ahead of the tractor
        _box(-60.0, left + 1.5, 60.0, left + 2.0),  # along the left side
    )
    sensor = RangeSensor(geometry, walls, rays_per_body=4, max_range=6.0)
    assert sensor.size == 8
    assert sensor.names()[0] == "tractor_range_0"
    assert sensor.names()[-1] == "trailer_range_3"

    tractor_rays = sensor.read(state)[:4]
    assert tractor_rays[0] == pytest.approx(2.0)  # ahead
    assert tractor_rays[1] == pytest.approx(1.5)  # left
    assert tractor_rays[2] == pytest.approx(6.0)  # behind: nothing, capped
    assert tractor_rays[3] == pytest.approx(6.0)  # right: nothing, capped

    # The fan turns with the body: rotated a quarter turn, the wall that was
    # ahead is now on the body's right.
    turned = geometry.assembled_state(Pose2D(20.0, 0.0, pi / 2.0), pi / 2.0)
    assert sensor.read(turned)[3] < 6.0


def test_range_sensor_without_geometry_and_with_bad_settings(vehicle_config) -> None:
    geometry = vehicle_config.geometry
    state = geometry.assembled_state(Pose2D(20.0, 0.0, 0.0), 0.0)
    empty = RangeSensor(geometry, (), rays_per_body=3, max_range=4.0)
    assert empty.read(state) == (4.0,) * 6
    with pytest.raises(ValueError, match="rays_per_body"):
        RangeSensor(geometry, (), rays_per_body=0, max_range=4.0)
    with pytest.raises(ValueError, match="max_range"):
        RangeSensor(geometry, (), rays_per_body=3, max_range=0.0)
