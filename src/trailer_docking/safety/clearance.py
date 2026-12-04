"""Distances from the vehicle bodies to walls and obstacles.

Two measurements are provided.

:func:`body_clearance` is the exact smallest gap between either chassis
footprint and a set of polygons.  The task uses it for the obstacle-proximity
reward term and reports it every step.

:class:`RangeSensor` casts a fixed fan of rays from the centre of each body
and returns, for every ray, the free distance beyond the body's own edge.
This is the obstacle information a learned controller receives: a few range
readings in the body frame, the planar equivalent of a ring of proximity
sensors.  It is computed from the simulator's ground-truth geometry; it is
not a model of a physical sensor (no noise, no beam width, no occlusion by
the other body).
"""

from __future__ import annotations

from collections.abc import Sequence
from math import cos, pi, sin

import numpy as np
from numpy.typing import NDArray

from trailer_docking.core.geometry import Bounds1D, VehicleGeometry
from trailer_docking.core.state import Point2D, Pose2D, VehicleState

FloatArray = NDArray[np.float64]
Polygon = Sequence[Point2D]


def _segments(polygons: Sequence[Polygon]) -> FloatArray:
    """Every polygon edge as a row ``(x1, y1, x2, y2)``."""

    rows = [
        (first.x, first.y, second.x, second.y)
        for polygon in polygons
        for first, second in zip(
            polygon, tuple(polygon[1:]) + tuple(polygon[:1]), strict=True
        )
    ]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def _point_segment_distances(points: FloatArray, segments: FloatArray) -> FloatArray:
    """Distance from each point (rows) to each segment (columns)."""

    start = segments[:, 0:2][None, :, :]
    delta = (segments[:, 2:4] - segments[:, 0:2])[None, :, :]
    offset = points[:, None, :] - start
    squared = np.maximum((delta**2).sum(axis=2), 1e-18)
    ratio = np.clip((offset * delta).sum(axis=2) / squared, 0.0, 1.0)
    nearest = start + ratio[:, :, None] * delta
    gap: FloatArray = np.hypot(
        points[:, None, 0] - nearest[:, :, 0], points[:, None, 1] - nearest[:, :, 1]
    )
    return gap


def _corners(polygon: Polygon) -> FloatArray:
    return np.asarray([(point.x, point.y) for point in polygon], dtype=np.float64)


def _overlap(first: FloatArray, second: FloatArray) -> bool:
    """Separating-axis test for two convex polygons."""

    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        normals = np.stack((-edges[:, 1], edges[:, 0]), axis=1)
        mine = first @ normals.T
        theirs = second @ normals.T
        if np.any(mine.max(axis=0) < theirs.min(axis=0)) or np.any(
            theirs.max(axis=0) < mine.min(axis=0)
        ):
            return False
    return True


def polygon_gap(first: Polygon, second: Polygon) -> float:
    """Smallest distance between two convex polygons; zero if they overlap."""

    a, b = _corners(first), _corners(second)
    if _overlap(a, b):
        return 0.0
    return float(
        min(
            float(np.min(_point_segment_distances(a, _segments([second])))),
            float(np.min(_point_segment_distances(b, _segments([first])))),
        )
    )


def body_clearance(
    state: VehicleState,
    vehicle: VehicleGeometry,
    polygons: Sequence[Polygon],
) -> float:
    """Smallest gap between either chassis footprint and any polygon.

    Returns infinity when there are no polygons and zero on contact.
    """

    if not polygons:
        return float("inf")
    bodies = (
        vehicle.tractor.footprint(state.tractor_pose),
        vehicle.trailer.footprint(state.trailer_pose),
    )
    return min(polygon_gap(body, polygon) for body in bodies for polygon in polygons)


def _exit_distance(x: Bounds1D, y: Bounds1D, angle: float) -> float:
    """Distance from a rectangle's centre to its edge along a body-frame ray."""

    half_length, half_width = x.span / 2.0, y.span / 2.0
    along, across = abs(cos(angle)), abs(sin(angle))
    return min(
        half_length / along if along > 1e-12 else float("inf"),
        half_width / across if across > 1e-12 else float("inf"),
    )


class RangeSensor:
    """A fan of range readings from the tractor and from the trailer.

    ``rays_per_body`` rays are spread evenly around each body, the first
    pointing straight ahead in that body's frame and the rest counter-
    clockwise.  A reading is the free distance from the body's edge to the
    first wall or obstacle along the ray, capped at ``max_range``.  Readings
    are ordered tractor first, then trailer.
    """

    def __init__(
        self,
        vehicle: VehicleGeometry,
        polygons: Sequence[Polygon],
        *,
        rays_per_body: int,
        max_range: float,
    ) -> None:
        if rays_per_body < 1:
            raise ValueError("rays_per_body must be at least 1")
        if not max_range > 0.0:
            raise ValueError("max_range must be positive")
        self.rays_per_body = rays_per_body
        self.max_range = float(max_range)
        self._segments = _segments(polygons)
        self._angles = np.asarray(
            [2.0 * pi * index / rays_per_body for index in range(rays_per_body)]
        )
        tractor, trailer = vehicle.tractor, vehicle.trailer
        self._bodies = tuple(
            (
                ((x.minimum + x.maximum) / 2.0, (y.minimum + y.maximum) / 2.0),
                np.asarray([_exit_distance(x, y, angle) for angle in self._angles]),
            )
            for x, y in (
                (tractor.footprint_x, tractor.footprint_y),
                (trailer.footprint_x, trailer.footprint_y),
            )
        )

    @property
    def size(self) -> int:
        return 2 * self.rays_per_body

    def _cast(self, origin: tuple[float, float], yaw: float) -> FloatArray:
        """Distance from *origin* to the first segment along every ray."""

        hits = np.full(self.rays_per_body, np.inf)
        if self._segments.shape[0] == 0:
            return hits
        directions = np.stack(
            (np.cos(self._angles + yaw), np.sin(self._angles + yaw)), axis=1
        )
        start = self._segments[:, 0:2]
        edge = self._segments[:, 2:4] - start
        offset = start - np.asarray(origin)
        # Solve origin + t * direction = start + u * edge for every pair.
        cross = (
            directions[:, None, 0] * edge[None, :, 1]
            - directions[:, None, 1] * edge[None, :, 0]
        )
        parallel = np.abs(cross) < 1e-12
        safe = np.where(parallel, 1.0, cross)
        along = (
            offset[None, :, 0] * edge[None, :, 1]
            - offset[None, :, 1] * edge[None, :, 0]
        ) / safe
        across = (
            offset[None, :, 0] * directions[:, None, 1]
            - offset[None, :, 1] * directions[:, None, 0]
        ) / safe
        valid = ~parallel & (along >= 0.0) & (across >= 0.0) & (across <= 1.0)
        nearest: FloatArray = np.where(valid, along, np.inf).min(axis=1)
        return nearest

    def read(self, state: VehicleState) -> tuple[float, ...]:
        """Free distance along every ray, in metres, capped at ``max_range``."""

        readings: list[float] = []
        for (centre, exits), pose in zip(
            self._bodies, (state.tractor_pose, state.trailer_pose), strict=True
        ):
            origin = _to_world(centre, pose)
            free = np.clip(self._cast(origin, pose.yaw) - exits, 0.0, self.max_range)
            readings.extend(float(value) for value in free)
        return tuple(readings)

    def names(self) -> tuple[str, ...]:
        return tuple(
            f"{body}_range_{index}"
            for body in ("tractor", "trailer")
            for index in range(self.rays_per_body)
        )


def _to_world(point: tuple[float, float], pose: Pose2D) -> tuple[float, float]:
    cos_yaw, sin_yaw = cos(pose.yaw), sin(pose.yaw)
    return (
        pose.x + point[0] * cos_yaw - point[1] * sin_yaw,
        pose.y + point[0] * sin_yaw + point[1] * cos_yaw,
    )
