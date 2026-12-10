"""Kinematic route planner with forward and reverse driving (Hybrid A*).

The geometric planners in :mod:`trailer_docking.paths.planners` move the
trailer's docking point as a point and never ask whether an articulated
vehicle can follow the result.  This planner searches over the tractor and
trailer's own low-speed kinematics instead, so every route it returns

* is a sequence of motions the vehicle model can execute, with a continuous
  steering angle that stays inside a fraction of the steering limit;
* keeps the complete tractor and trailer bodies clear of the dock walls, the
  static obstacles, and the workspace boundary by a set margin;
* keeps the articulation angle inside a fraction of the soft limit; and
* may contain forward segments (pull up, straighten, then back in), marked
  per segment in :attr:`ReferencePath.directions`.

Method
------
The search runs **backward in time from the dock**.  Its root is the vehicle
standing straight on the bay centreline just outside the opening; the final
straight reverse leg into the bay is appended afterwards.  From the root the
model is driven away from the dock until it reaches the start pose.  Because
the kinematics are time-reversible, playing a found sequence back gives a
route from the start into the dock.  Searching this way puts the exact pose
where it matters, at the dock, and the tolerance at the start, where the
tracking controller absorbs it as an ordinary initial error.  It also means a
real reverse motion is simulated as a forward one, which is the numerically
stable direction for a trailer.

Nodes are ``(tractor x, tractor y, tractor yaw, articulation, driving
direction)`` on a grid; each also carries a steering level.  An edge drives
a fixed distance while the steering angle ramps linearly by at most one
level, so the steering demand is continuous and slow.  Collision is tested
against a distance field with each body covered by circles, which is
conservative; the finished route is then re-checked with the exact footprint
test the task itself uses.

The heuristic is the larger of an obstacle-aware grid distance and the
drive length of a car alone between the two poses at the tightest turn the
combination can sustain.  The search is weighted A*, so routes are feasible
and reasonable, not shortest.

The search may end anywhere on the start vehicle's own axis within a set
reach, and a straight link is added from the start pose to that point: the
vehicle pulls straight forward or back to join the route.

Limits: the route is planned for the kinematic model at low speed with no
slip; the steering-rate limit is respected only through the per-edge steering
ramp; the start pose is met within a tolerance rather than exactly; a route
can contain more gear changes than a skilled driver would use; and starts
that need a full U-turn are usually not solved within the search budget.
"""

from __future__ import annotations

import atexit
import hashlib
import heapq
import json
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, cos, floor, hypot, pi, sin, tan
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from trailer_docking.core.geometry import Bounds1D, DockGeometry, VehicleGeometry
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import Point2D, Pose2D, VehicleState, wrap_angle
from trailer_docking.paths.generators import ENTRY_STANDOFF
from trailer_docking.paths.reference import ReferencePath
from trailer_docking.safety.collision import (
    dock_wall_polygons,
    vehicle_dock_collision,
    vehicle_obstacle_contacts,
)

FloatGrid = NDArray[np.float64]
Bounds = tuple[Bounds1D, Bounds1D]

REVERSE, FORWARD = -1, 1


class KinematicPlanningError(ValueError):
    """Raised when no feasible route is found."""


@dataclass(frozen=True, slots=True)
class PlannerSettings:
    """Search resolution, margins, and costs.

    Lengths given as fractions are relative to the trailer's hitch-to-axle
    distance, so one set of values serves the compact and full-size vehicles.
    """

    step_fraction: float = 0.35
    """Distance driven along one edge."""
    substeps: int = 4
    """Integration and collision-check points along one edge."""
    cell_fraction: float = 0.2
    """Position grid cell."""
    yaw_bins: int = 36
    articulation_bins_per_side: int = 4
    steering_levels_per_side: int = 2
    steering_fraction: float = 0.7
    """Largest planned steering angle as a fraction of the steering limit."""
    articulation_fraction: float = 0.9
    """Largest planned articulation as a fraction of the soft limit."""
    body_clearance: float = 0.3
    """Room in metres kept around both bodies."""
    reverse_cost: float = 1.5
    """Cost per metre driven in reverse."""
    forward_cost: float = 1.0
    """Cost per metre driven forward.  Raising it above ``reverse_cost`` asks
    for less forward travel; on the yard start distribution values up to 5
    left the forward share of the routes unchanged (about 18 % of length),
    because the pull-ups that remain are ones the geometry requires."""
    gear_change_cost_fraction: float = 3.0
    steering_cost: float = 0.1
    steering_change_cost: float = 0.3
    articulation_cost: float = 0.4
    proximity_cost: float = 1.0
    """Extra cost per metre when a body is within twice the clearance."""
    heuristic_weight: float = 2.0
    start_position_fraction: float = 0.08
    """Sideways position tolerance at the start pose."""
    start_join_fraction: float = 1.5
    """How far the vehicle may drive straight along its own axis from the
    start pose to join the route."""
    start_angle_tolerance: float = 0.2
    """Trailer-yaw and articulation tolerance at the start pose, radians."""
    region_padding_fraction: float = 2.5
    """Search region beyond the start and dock when no workspace is given."""
    max_expansions: int = 60_000

    def __post_init__(self) -> None:
        for name in ("substeps", "yaw_bins", "max_expansions"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0.0 < self.steering_fraction <= 1.0:
            raise ValueError("steering_fraction must be in (0, 1]")
        if not 0.0 < self.articulation_fraction <= 1.0:
            raise ValueError("articulation_fraction must be in (0, 1]")


DEFAULT_SETTINGS = PlannerSettings()


@dataclass(frozen=True, slots=True)
class PlannedRoute:
    """A route with the vehicle poses it was planned through.

    ``states`` holds ``(tractor x, tractor y, tractor yaw, trailer yaw)`` for
    every path point from the dock target to the start, so a caller can draw
    or re-check the swept bodies.
    """

    path: ReferencePath
    states: tuple[tuple[float, float, float, float], ...]
    expansions: int
    gear_changes: int
    forward_length: float
    reverse_length: float


class _DistanceField:
    """Distance from any point to the nearest wall, obstacle, or boundary."""

    def __init__(
        self,
        polygons: Sequence[Sequence[Point2D]],
        x_bounds: Bounds1D,
        y_bounds: Bounds1D,
        resolution: float,
        *,
        hard_boundary: bool,
    ) -> None:
        self.resolution = resolution
        self.x_min = x_bounds.minimum
        self.y_min = y_bounds.minimum
        self.columns = max(ceil(x_bounds.span / resolution) + 1, 2)
        self.rows = max(ceil(y_bounds.span / resolution) + 1, 2)
        xs = self.x_min + resolution * np.arange(self.columns)
        ys = self.y_min + resolution * np.arange(self.rows)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        distance = np.full(grid_x.shape, np.inf)
        for polygon in polygons:
            distance = np.minimum(distance, _polygon_distance(grid_x, grid_y, polygon))
        if hard_boundary:
            edge = np.minimum(
                np.minimum(grid_x - x_bounds.minimum, x_bounds.maximum - grid_x),
                np.minimum(grid_y - y_bounds.minimum, y_bounds.maximum - grid_y),
            )
            distance = np.minimum(distance, np.maximum(edge, 0.0))
        # Reading the nearest cell can overstate the true distance by up to
        # half a cell diagonal; take that off so every reading is safe.
        self.values: list[list[float]] = np.maximum(
            distance - resolution * 0.7072, 0.0
        ).tolist()

    def at(self, x: float, y: float) -> float:
        """Safe distance at a point; zero outside the mapped region."""

        column = int((x - self.x_min) / self.resolution + 0.5)
        row = int((y - self.y_min) / self.resolution + 0.5)
        if 0 <= column < self.columns and 0 <= row < self.rows:
            return self.values[column][row]
        return 0.0


def _polygon_distance(
    grid_x: FloatGrid, grid_y: FloatGrid, polygon: Sequence[Point2D]
) -> FloatGrid:
    """Distance from every grid point to a convex polygon; zero inside it."""

    points = list(polygon)
    area = sum(
        first.x * second.y - second.x * first.y
        for first, second in zip(points, points[1:] + points[:1], strict=True)
    )
    if area < 0.0:
        points.reverse()
    distance = np.full(grid_x.shape, np.inf)
    inside = np.ones(grid_x.shape, dtype=bool)
    for first, second in zip(points, points[1:] + points[:1], strict=True):
        dx, dy = second.x - first.x, second.y - first.y
        squared = dx * dx + dy * dy
        ratio = np.clip(
            ((grid_x - first.x) * dx + (grid_y - first.y) * dy) / squared, 0.0, 1.0
        )
        distance = np.minimum(
            distance,
            np.hypot(grid_x - (first.x + ratio * dx), grid_y - (first.y + ratio * dy)),
        )
        inside &= (dx * (grid_y - first.y) - dy * (grid_x - first.x)) >= 0.0
    result: FloatGrid = np.where(inside, 0.0, distance)
    return result


def _circle_cover(
    x_min: float, x_max: float, half_width: float
) -> tuple[tuple[float, ...], float]:
    """Centres along a body's axis and the radius that covers its rectangle."""

    length = x_max - x_min
    count = max(ceil(length / half_width), 1)
    spacing = length / count
    radius = hypot(spacing / 2.0, half_width)
    centres = tuple(x_min + spacing * (index + 0.5) for index in range(count))
    return centres, radius


class _Model:
    """The vehicle's kinematics per metre driven, with plain floats."""

    def __init__(self, vehicle: VehicleGeometry) -> None:
        tractor, trailer = vehicle.tractor, vehicle.trailer
        self.wheelbase = tractor.wheelbase
        self.hitch_a = tractor.hitch_longitudinal
        self.hitch_b = tractor.hitch_lateral
        self.trailer_length = trailer.hitch_to_axle
        self.rear_overhang = trailer.rear_overhang
        tractor_x, tractor_y = tractor.footprint_x, tractor.footprint_y
        trailer_x, trailer_y = trailer.footprint_x, trailer.footprint_y
        self.tractor_lateral = (tractor_y.minimum + tractor_y.maximum) / 2.0
        self.trailer_lateral = (trailer_y.minimum + trailer_y.maximum) / 2.0
        self.tractor_centres, self.tractor_radius = _circle_cover(
            tractor_x.minimum, tractor_x.maximum, tractor_y.span / 2.0
        )
        self.trailer_centres, self.trailer_radius = _circle_cover(
            trailer_x.minimum, trailer_x.maximum, trailer_y.span / 2.0
        )

    def advance(
        self,
        x: float,
        y: float,
        yaw: float,
        trailer_yaw: float,
        steering: float,
        distance: float,
    ) -> tuple[float, float, float, float]:
        """Drive the tractor rear axle a signed *distance*, midpoint rule."""

        curvature = tan(steering) / self.wheelbase

        def trailer_rate(tractor_yaw: float, hitched_yaw: float) -> float:
            articulation = tractor_yaw - hitched_yaw
            return (
                (1.0 - self.hitch_b * curvature) * sin(articulation)
                + self.hitch_a * curvature * cos(articulation)
            ) / self.trailer_length

        half = distance / 2.0
        middle_yaw = yaw + curvature * half
        middle_trailer = trailer_yaw + trailer_rate(yaw, trailer_yaw) * half
        return (
            x + cos(middle_yaw) * distance,
            y + sin(middle_yaw) * distance,
            yaw + curvature * distance,
            trailer_yaw + trailer_rate(middle_yaw, middle_trailer) * distance,
        )

    def trailer_axle(
        self, x: float, y: float, yaw: float, trailer_yaw: float
    ) -> tuple[float, float]:
        cos_yaw, sin_yaw = cos(yaw), sin(yaw)
        hitch_x = x + self.hitch_a * cos_yaw - self.hitch_b * sin_yaw
        hitch_y = y + self.hitch_a * sin_yaw + self.hitch_b * cos_yaw
        return (
            hitch_x - self.trailer_length * cos(trailer_yaw),
            hitch_y - self.trailer_length * sin(trailer_yaw),
        )

    def docking_point(
        self, x: float, y: float, yaw: float, trailer_yaw: float
    ) -> tuple[float, float]:
        axle_x, axle_y = self.trailer_axle(x, y, yaw, trailer_yaw)
        return (
            axle_x - self.rear_overhang * cos(trailer_yaw),
            axle_y - self.rear_overhang * sin(trailer_yaw),
        )

    def clearance(
        self,
        field: _DistanceField,
        x: float,
        y: float,
        yaw: float,
        trailer_yaw: float,
    ) -> float:
        """Smallest room around either body; negative when one overlaps."""

        cos_yaw, sin_yaw = cos(yaw), sin(yaw)
        room = float("inf")
        offset = self.tractor_lateral
        for centre in self.tractor_centres:
            room = min(
                room,
                field.at(
                    x + centre * cos_yaw - offset * sin_yaw,
                    y + centre * sin_yaw + offset * cos_yaw,
                )
                - self.tractor_radius,
            )
            if room < 0.0:
                return room
        axle_x, axle_y = self.trailer_axle(x, y, yaw, trailer_yaw)
        cos_yaw, sin_yaw = cos(trailer_yaw), sin(trailer_yaw)
        offset = self.trailer_lateral
        for centre in self.trailer_centres:
            room = min(
                room,
                field.at(
                    axle_x + centre * cos_yaw - offset * sin_yaw,
                    axle_y + centre * sin_yaw + offset * cos_yaw,
                )
                - self.trailer_radius,
            )
            if room < 0.0:
                return room
        return room


def _grid_distances(
    field: _DistanceField,
    origin: tuple[float, float],
    cell: float,
    radius: float,
) -> tuple[list[list[float]], int, int]:
    """Shortest free-space distance from *origin* to every coarse grid cell.

    A cell is free when a disc of *radius* fits there.  This is the
    obstacle-aware part of the search heuristic.
    """

    span_x = field.resolution * (field.columns - 1)
    span_y = field.resolution * (field.rows - 1)
    columns = max(ceil(span_x / cell) + 1, 2)
    rows = max(ceil(span_y / cell) + 1, 2)
    free = [
        [
            field.at(field.x_min + column * cell, field.y_min + row * cell) >= radius
            for row in range(rows)
        ]
        for column in range(columns)
    ]
    distance = [[float("inf")] * rows for _ in range(columns)]
    start = (
        min(max(round((origin[0] - field.x_min) / cell), 0), columns - 1),
        min(max(round((origin[1] - field.y_min) / cell), 0), rows - 1),
    )
    distance[start[0]][start[1]] = 0.0
    frontier: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    diagonal = cell * 2.0**0.5
    while frontier:
        travelled, column, row = heapq.heappop(frontier)
        if travelled > distance[column][row]:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                next_column, next_row = column + dx, row + dy
                if (
                    (dx == 0 and dy == 0)
                    or not 0 <= next_column < columns
                    or not 0 <= next_row < rows
                    or not free[next_column][next_row]
                ):
                    continue
                step = travelled + (diagonal if dx and dy else cell)
                if step < distance[next_column][next_row]:
                    distance[next_column][next_row] = step
                    heapq.heappush(frontier, (step, next_column, next_row))
    return distance, columns, rows


class _TurningTable:
    """Shortest drive for a car alone between two poses, ignoring obstacles.

    This is the non-holonomic half of the search heuristic: a car that can
    drive forward and backward with a minimum turning radius (a Reeds-Shepp
    car), tabulated over relative position and heading by value iteration.
    It tells the search how much manoeuvring a heading or sideways offset
    costs, which plain distance does not.  The table depends only on the
    turning radius and the extent, so it is cached.
    """

    HEADINGS = 24

    def __init__(self, radius: float, extent: float) -> None:
        turn = 2.0 * pi / self.HEADINGS
        self.arc = radius * turn
        self.cell = self.arc / 2.0
        self.half = ceil(extent / self.cell)
        size = 2 * self.half + 1
        values = np.full((self.HEADINGS, size, size), np.inf)
        values[0, self.half, self.half] = 0.0
        chord = 2.0 * radius * sin(turn / 2.0)
        moves: list[tuple[int, int, int, int]] = []
        for heading in range(self.HEADINGS):
            yaw = heading * turn
            for direction in (1.0, -1.0):
                for change in (-1, 0, 1):
                    travel = self.arc if change == 0 else chord
                    along = yaw + direction * change * turn / 2.0
                    moves.append(
                        (
                            heading,
                            (heading + int(direction) * change) % self.HEADINGS,
                            round(direction * travel * cos(along) / self.cell),
                            round(direction * travel * sin(along) / self.cell),
                        )
                    )
        for _ in range(4 * size):
            previous = values.copy()
            for heading, reached, dx, dy in moves:
                # Cost at a pose is one move plus the cost where it leads.
                shifted = np.full((size, size), np.inf)
                source = values[reached]
                x_from, x_to = max(dx, 0), size + min(dx, 0)
                y_from, y_to = max(dy, 0), size + min(dy, 0)
                shifted[x_from - dx : x_to - dx, y_from - dy : y_to - dy] = source[
                    x_from:x_to, y_from:y_to
                ]
                np.minimum(values[heading], shifted + self.arc, out=values[heading])
            if np.array_equal(
                np.nan_to_num(values, posinf=-1.0),
                np.nan_to_num(previous, posinf=-1.0),
            ):
                break
        self.turn = turn
        self.values: list[list[list[float]]] = values.tolist()

    def cost(self, dx: float, dy: float, heading: float) -> float:
        """Drive length between poses a relative ``(dx, dy, heading)`` apart."""

        column = round(dx / self.cell) + self.half
        row = round(dy / self.cell) + self.half
        size = 2 * self.half + 1
        if not (0 <= column < size and 0 <= row < size):
            return hypot(dx, dy)
        value = self.values[round(heading / self.turn) % self.HEADINGS][column][row]
        return hypot(dx, dy) if value == float("inf") else value


_TURNING_TABLES: dict[tuple[float, float], _TurningTable] = {}


def _turning_table(radius: float, extent: float) -> _TurningTable:
    key = (round(radius, 3), round(extent, 0))
    if key not in _TURNING_TABLES:
        _TURNING_TABLES[key] = _TurningTable(radius, key[1])
    return _TURNING_TABLES[key]


def _search_region(
    points: Sequence[tuple[float, float]], padding: float, bounds: Bounds | None
) -> tuple[Bounds1D, Bounds1D, bool]:
    if bounds is not None:
        return bounds[0], bounds[1], True
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (
        Bounds1D(min(xs) - padding, max(xs) + padding),
        Bounds1D(min(ys) - padding, max(ys) + padding),
        False,
    )


def plan_kinematic_route(
    vehicle: VehicleGeometry,
    dock: DockGeometry,
    state: VehicleState,
    obstacles: Sequence[Obstacle] = (),
    *,
    bounds: Bounds | None = None,
    limits_steering: float = 0.5,
    limits_articulation: float = 0.6,
    settings: PlannerSettings = DEFAULT_SETTINGS,
    should_cancel: Callable[[], bool] | None = None,
) -> PlannedRoute:
    """Plan a feasible, collision-checked route from *state* into the dock.

    *limits_steering* and *limits_articulation* are the vehicle's steering
    limit and soft articulation limit in radians; the planner uses the
    fractions of them given in *settings*.  *bounds* is the workspace the
    bodies must stay inside; without it the search is confined to a padded
    box around the start and the dock.

    Raises :class:`KinematicPlanningError` when the search finds no route, or
    :class:`CancelledError` when the caller requests cancellation.
    """

    if should_cancel is not None and should_cancel():
        raise CancelledError
    model = _Model(vehicle)
    unit = model.trailer_length
    step = settings.step_fraction * unit
    cell = settings.cell_fraction * unit
    sub = step / settings.substeps
    yaw_bin = 2.0 * pi / settings.yaw_bins
    max_articulation = settings.articulation_fraction * limits_articulation
    articulation_bin = max_articulation / settings.articulation_bins_per_side
    levels = settings.steering_levels_per_side
    steering_unit = settings.steering_fraction * limits_steering / levels
    min_radius = model.wheelbase / tan(levels * steering_unit)
    clearance = settings.body_clearance
    gear_cost = settings.gear_change_cost_fraction * unit

    # Root: straight on the centreline with the docking point just outside
    # the opening, facing out of the bay.
    target_yaw = dock.target_trailer_yaw
    goal = dock.target_position
    entry_distance = (
        dock.interior_depth
        + ENTRY_STANDOFF
        - ((goal.x * cos(target_yaw)) + (goal.y * sin(target_yaw)))
    )
    entry = (
        goal.x + entry_distance * cos(target_yaw),
        goal.y + entry_distance * sin(target_yaw),
    )
    reach = model.rear_overhang + model.trailer_length
    hitch = (entry[0] + reach * cos(target_yaw), entry[1] + reach * sin(target_yaw))
    root = (
        hitch[0] - model.hitch_a * cos(target_yaw) + model.hitch_b * sin(target_yaw),
        hitch[1] - model.hitch_a * sin(target_yaw) - model.hitch_b * cos(target_yaw),
        target_yaw,
        target_yaw,
    )

    start = (
        state.tractor_pose.x,
        state.tractor_pose.y,
        state.tractor_pose.yaw,
        state.trailer_pose.yaw,
    )
    start_dock = model.docking_point(*start)
    start_articulation = wrap_angle(start[2] - start[3])

    body = (
        vehicle.tractor.footprint_x.maximum + model.trailer_length + model.rear_overhang
    )
    x_bounds, y_bounds, hard = _search_region(
        (start[:2], start_dock, root[:2], entry, (goal.x, goal.y)),
        settings.region_padding_fraction * unit + body,
        bounds,
    )
    polygons = [
        *dock_wall_polygons(dock).values(),
        *(obstacle.polygon() for obstacle in obstacles),
    ]
    resolution = min(cell, vehicle.trailer.footprint_y.span / 6.0)
    field = _DistanceField(polygons, x_bounds, y_bounds, resolution, hard_boundary=hard)
    if model.clearance(field, *root) < 0.0:
        raise KinematicPlanningError(
            "the vehicle cannot stand straight in front of the dock: a wall,"
            " obstacle, or the workspace boundary is in the way"
        )
    if model.clearance(field, *start) < 0.0:
        raise KinematicPlanningError(
            "the start pose leaves too little room around the vehicle to plan"
        )

    grid, grid_columns, grid_rows = _grid_distances(
        field, start[:2], cell * 2.0, vehicle.tractor.footprint_y.span / 2.0
    )
    grid_cell = cell * 2.0

    # A turn held for long settles at sin(articulation) = trailer length /
    # radius, so the articulation limit, not the steering limit, usually sets
    # the tightest turn the combination can sustain.
    sustained_radius = max(min_radius, unit / sin(max_articulation))
    table = _turning_table(
        sustained_radius, min(hypot(x_bounds.span, y_bounds.span), 12.0 * unit)
    )
    start_cos, start_sin = cos(start[2]), sin(start[2])

    def heuristic(x: float, y: float, yaw: float) -> float:
        column = min(max(round((x - field.x_min) / grid_cell), 0), grid_columns - 1)
        row = min(max(round((y - field.y_min) / grid_cell), 0), grid_rows - 1)
        travel = grid[column][row]
        if travel == float("inf"):
            travel = hypot(x - start[0], y - start[1])
        dx, dy = x - start[0], y - start[1]
        manoeuvre = table.cost(
            dx * start_cos + dy * start_sin,
            -dx * start_sin + dy * start_cos,
            wrap_angle(yaw - start[2]),
        )
        return max(travel - grid_cell, manoeuvre - table.arc, 0.0)

    position_tolerance = settings.start_position_fraction * unit
    angle_tolerance = settings.start_angle_tolerance

    join_reach = settings.start_join_fraction * unit
    axis_cos, axis_sin = cos(start[3]), sin(start[3])

    def join_offset(x: float, y: float, yaw: float, trailer_yaw: float) -> float | None:
        """How far along its own axis the start vehicle is from this pose.

        The vehicle may drive straight forward (positive) or back (negative)
        from its start pose to join the route, so the search may end anywhere
        on that line.  ``None`` when the pose is not on it.
        """

        if abs(wrap_angle(trailer_yaw - start[3])) > angle_tolerance:
            return None
        if abs(wrap_angle(yaw - trailer_yaw) - start_articulation) > angle_tolerance:
            return None
        point = model.docking_point(x, y, yaw, trailer_yaw)
        dx, dy = point[0] - start_dock[0], point[1] - start_dock[1]
        if abs(-dx * axis_sin + dy * axis_cos) > position_tolerance:
            return None
        along = dx * axis_cos + dy * axis_sin
        return along if abs(along) <= max(join_reach, position_tolerance) else None

    def at_start(x: float, y: float, yaw: float, trailer_yaw: float) -> bool:
        return join_offset(x, y, yaw, trailer_yaw) is not None

    # The steering level is left out of the key on purpose: keeping only the
    # cheapest steering state per pose cell makes the search several times
    # faster at the price of occasionally missing a better route.
    Key = tuple[int, int, int, int, int]

    def key(node: tuple[float, float, float, float], gear: int) -> Key:
        return (
            floor(node[0] / cell),
            floor(node[1] / cell),
            floor(wrap_angle(node[2]) / yaw_bin),
            floor(wrap_angle(node[2] - node[3]) / articulation_bin),
            gear,
        )

    # Each record: cost so far, pose, steering level, direction of the edge
    # that reached it (0 at the root), parent key, and the poses along the
    # edge from the parent.
    Record = tuple[
        float,
        tuple[float, float, float, float],
        int,
        int,
        Key | None,
        tuple[tuple[float, float, float, float], ...],
    ]
    root_key = key(root, 0)
    records: dict[Key, Record] = {root_key: (0.0, root, 0, 0, None, ())}
    frontier: list[tuple[float, int, Key]] = [(0.0, 0, root_key)]
    closed: set[Key] = set()
    counter = 0
    expansions = 0
    found: Key | None = None
    while frontier:
        if should_cancel is not None and should_cancel():
            raise CancelledError
        _, _, current = heapq.heappop(frontier)
        if current in closed:
            continue
        closed.add(current)
        cost, pose, level, gear, _, _ = records[current]
        if at_start(*pose):
            found = current
            break
        expansions += 1
        if expansions > settings.max_expansions:
            break
        for direction in (REVERSE, FORWARD):
            # Backward in time the tractor moves opposite to the real motion.
            signed = -direction * sub
            for change in (-1, 0, 1):
                next_level = level + change
                if abs(next_level) > levels:
                    continue
                x, y, yaw, trailer_yaw = pose
                poses = []
                room = float("inf")
                feasible = True
                for index in range(settings.substeps):
                    ratio = (index + 0.5) / settings.substeps
                    steering = (level + change * ratio) * steering_unit
                    x, y, yaw, trailer_yaw = model.advance(
                        x, y, yaw, trailer_yaw, steering, signed
                    )
                    if abs(wrap_angle(yaw - trailer_yaw)) > max_articulation:
                        feasible = False
                        break
                    room = min(room, model.clearance(field, x, y, yaw, trailer_yaw))
                    if room < clearance:
                        feasible = False
                        break
                    poses.append((x, y, yaw, trailer_yaw))
                if not feasible:
                    continue
                node = (x, y, yaw, trailer_yaw)
                node_key = key(node, direction)
                if node_key in closed:
                    continue
                articulation = abs(wrap_angle(yaw - trailer_yaw)) / max_articulation
                edge = step * (
                    (
                        settings.reverse_cost
                        if direction == REVERSE
                        else settings.forward_cost
                    )
                    + settings.steering_cost * abs(next_level) / levels
                    + settings.articulation_cost * articulation**2
                    + (
                        settings.proximity_cost * (1.0 - (room - clearance) / clearance)
                        if room < 2.0 * clearance
                        else 0.0
                    )
                )
                edge += settings.steering_change_cost * step * abs(change)
                if gear not in (0, direction):
                    edge += gear_cost
                total = cost + edge
                known = records.get(node_key)
                if known is not None and known[0] <= total:
                    continue
                records[node_key] = (
                    total,
                    node,
                    next_level,
                    direction,
                    current,
                    tuple(poses),
                )
                counter += 1
                heapq.heappush(
                    frontier,
                    (
                        total + settings.heuristic_weight * heuristic(x, y, yaw),
                        counter,
                        node_key,
                    ),
                )
    if found is None:
        raise KinematicPlanningError(
            "no feasible route from the start pose to the dock was found"
            f" within {settings.max_expansions} search steps"
        )

    # Walk back to the root; the result is ordered start to dock, so reverse.
    edges: list[tuple[int, tuple[tuple[float, float, float, float], ...]]] = []
    cursor: Key | None = found
    while cursor is not None:
        _, _, _, edge_gear, parent, edge_poses = records[cursor]
        if parent is not None:
            edges.append((edge_gear, edge_poses))
        cursor = parent
    edges.reverse()

    goal_pose = (
        root[0] - entry_distance * cos(target_yaw),
        root[1] - entry_distance * sin(target_yaw),
        target_yaw,
        target_yaw,
    )
    states = [goal_pose, root]
    directions = [REVERSE]
    for edge_gear, edge_poses in edges:
        for pose in edge_poses:
            states.append(pose)
            directions.append(edge_gear)
    # Straight link between the start pose and the place the search ended.
    # Driving forward from the start reaches a pose ahead of it, and so on.
    offset = join_offset(*states[-1]) or 0.0
    pieces = ceil(abs(offset) / step) if abs(offset) > position_tolerance else 0
    for index in range(pieces - 1, -1, -1):
        along = offset * index / pieces
        states.append(
            (
                start[0] + along * axis_cos,
                start[1] + along * axis_sin,
                start[2],
                start[3],
            )
        )
        directions.append(FORWARD if offset > 0.0 else REVERSE)
    points = [Point2D(*model.docking_point(*pose)) for pose in states]
    # Drop repeated points, which a path cannot contain.
    kept_points, kept_states, kept_directions = [points[0]], [states[0]], []
    for point, pose, direction in zip(points[1:], states[1:], directions, strict=True):
        if hypot(point.x - kept_points[-1].x, point.y - kept_points[-1].y) > 1e-6:
            kept_points.append(point)
            kept_states.append(pose)
            kept_directions.append(direction)
    route = PlannedRoute(
        path=ReferencePath(tuple(kept_points), tuple(kept_directions)),
        states=tuple(kept_states),
        expansions=expansions,
        gear_changes=sum(
            first != second for first, second in pairwise(kept_directions)
        ),
        forward_length=sum(
            length
            for length, direction in zip(
                ReferencePath(tuple(kept_points)).segment_lengths,
                kept_directions,
                strict=True,
            )
            if direction == FORWARD
        ),
        reverse_length=sum(
            length
            for length, direction in zip(
                ReferencePath(tuple(kept_points)).segment_lengths,
                kept_directions,
                strict=True,
            )
            if direction == REVERSE
        ),
    )
    contacts = route_contacts(route, vehicle, dock, obstacles)
    if contacts:
        raise KinematicPlanningError(
            f"the planned route touches {', '.join(sorted(contacts))}"
        )
    return route


def route_states(
    route: PlannedRoute, vehicle: VehicleGeometry
) -> tuple[VehicleState, ...]:
    """The planned poses as shared vehicle states, dock target first."""

    return tuple(
        vehicle.assembled_state(Pose2D(x, y, wrap_angle(yaw)), wrap_angle(trailer_yaw))
        for x, y, yaw, trailer_yaw in route.states
    )


def route_contacts(
    route: PlannedRoute,
    vehicle: VehicleGeometry,
    dock: DockGeometry,
    obstacles: Sequence[Obstacle] = (),
) -> set[str]:
    """Every wall or obstacle the planned bodies touch, by the task's own test.

    The pose at the dock target itself is skipped: there the trailer stands
    against the rear wall's collision margin by design.
    """

    contacts: set[str] = set()
    for state in route_states(route, vehicle)[1:]:
        contacts.update(vehicle_dock_collision(state, vehicle, dock).contacts)
        contacts.update(vehicle_obstacle_contacts(state, vehicle, obstacles))
    return contacts


# ------------------------------------------------------------------ caching

ROUTE_CACHE_ENVIRONMENT = "TRAILER_DOCKING_ROUTE_CACHE"
"""Directory for a persistent route cache.  Unset (the default) keeps routes
in memory for the life of the process only."""
START_QUANTUM_FRACTION = 0.15
"""Start positions are snapped to this fraction of the trailer length before
planning, so nearby starts share one route."""
START_ANGLE_QUANTUM = 0.1
"""Start trailer yaw and articulation are snapped to this many radians."""
_SAVE_EVERY = 20

StoredRoute = tuple[tuple[tuple[float, float], ...], tuple[int, ...]]


@dataclass(slots=True)
class PlannerStatistics:
    """Counts of what the cached planner did in this process."""

    planned: int = 0
    cache_hits: int = 0
    failed: int = 0
    seconds: float = 0.0


STATISTICS = PlannerStatistics()


class _RouteCache:
    """Routes of one layout keyed by snapped start pose, optionally on disk."""

    def __init__(self, layout: str) -> None:
        self.routes: dict[str, StoredRoute | None] = {}
        self.file: Path | None = None
        self._unsaved = 0
        directory = os.environ.get(ROUTE_CACHE_ENVIRONMENT)
        if directory:
            digest = hashlib.sha256(layout.encode()).hexdigest()[:24]
            self.file = Path(directory) / f"routes-{digest}.json"
            if self.file.exists():
                try:
                    stored = json.loads(self.file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    stored = {}
                if stored.get("layout") == layout:
                    for name, route in stored.get("routes", {}).items():
                        self.routes[name] = (
                            None
                            if route is None
                            else (
                                tuple((float(x), float(y)) for x, y in route[0]),
                                tuple(int(value) for value in route[1]),
                            )
                        )
            atexit.register(self.save)
        self.layout = layout

    def put(self, name: str, route: StoredRoute | None) -> None:
        self.routes[name] = route
        self._unsaved += 1
        if self._unsaved >= _SAVE_EVERY:
            self.save()

    def save(self) -> None:
        if self.file is None or self._unsaved == 0:
            return
        self._unsaved = 0
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.file.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps({"layout": self.layout, "routes": self.routes}),
                encoding="utf-8",
            )
            temporary.replace(self.file)
        except OSError:
            # The cache is an optimization; a read-only or contended
            # directory must not stop a run.
            return


_CACHES: dict[str, _RouteCache] = {}


def clear_route_cache() -> None:
    """Forget every route held in memory (files on disk are kept)."""

    _CACHES.clear()


def cached_kinematic_route(
    vehicle: VehicleGeometry,
    dock: DockGeometry,
    state: VehicleState,
    obstacles: Sequence[Obstacle] = (),
    *,
    bounds: Bounds | None = None,
    limits_steering: float = 0.5,
    limits_articulation: float = 0.6,
    settings: PlannerSettings = DEFAULT_SETTINGS,
) -> ReferencePath:
    """:func:`plan_kinematic_route` for a snapped start pose, with a cache.

    The start pose is snapped to a coarse grid (see
    ``START_QUANTUM_FRACTION``), so starts that differ by less than a grid
    cell get the same route and begin with a correspondingly small tracking
    error.  A start that cannot be planned is remembered too, so it is not
    searched again.  Planning is deterministic, so the cache never changes a
    result, only when it is computed.
    """

    layout = repr(
        (
            vehicle,
            dock,
            tuple(obstacles),
            bounds,
            limits_steering,
            limits_articulation,
            settings,
            START_QUANTUM_FRACTION,
            START_ANGLE_QUANTUM,
        )
    )
    cache = _CACHES.get(layout)
    if cache is None:
        cache = _CACHES[layout] = _RouteCache(layout)
    quantum = START_QUANTUM_FRACTION * vehicle.trailer.hitch_to_axle
    point = vehicle.trailer.rear_face(state.trailer_pose)
    snapped_point = Point2D(
        round(point.x / quantum) * quantum, round(point.y / quantum) * quantum
    )
    snapped_yaw = round(state.trailer_pose.yaw / START_ANGLE_QUANTUM)
    snapped_articulation = round(state.articulation_angle / START_ANGLE_QUANTUM)
    name = (
        f"{round(point.x / quantum)},{round(point.y / quantum)},"
        f"{snapped_yaw},{snapped_articulation}"
    )
    if name in cache.routes:
        STATISTICS.cache_hits += 1
        stored = cache.routes[name]
    else:
        trailer_yaw = wrap_angle(snapped_yaw * START_ANGLE_QUANTUM)
        tractor_yaw = wrap_angle(
            trailer_yaw + snapped_articulation * START_ANGLE_QUANTUM
        )
        reach = vehicle.trailer.rear_overhang + vehicle.trailer.hitch_to_axle
        hitch_x = snapped_point.x + reach * cos(trailer_yaw)
        hitch_y = snapped_point.y + reach * sin(trailer_yaw)
        tractor = vehicle.tractor
        snapped = vehicle.assembled_state(
            Pose2D(
                hitch_x
                - tractor.hitch_longitudinal * cos(tractor_yaw)
                + tractor.hitch_lateral * sin(tractor_yaw),
                hitch_y
                - tractor.hitch_longitudinal * sin(tractor_yaw)
                - tractor.hitch_lateral * cos(tractor_yaw),
                tractor_yaw,
            ),
            trailer_yaw,
        )
        began = time.perf_counter()
        try:
            route = plan_kinematic_route(
                vehicle,
                dock,
                snapped,
                obstacles,
                bounds=bounds,
                limits_steering=limits_steering,
                limits_articulation=limits_articulation,
                settings=settings,
            )
        except KinematicPlanningError:
            stored = None
            STATISTICS.failed += 1
        else:
            stored = (
                tuple((p.x, p.y) for p in route.path.points),
                route.path.directions,
            )
            STATISTICS.planned += 1
        STATISTICS.seconds += time.perf_counter() - began
        cache.put(name, stored)
    if stored is None:
        raise KinematicPlanningError(
            "no feasible route from the start pose to the dock was found"
        )
    return ReferencePath(tuple(Point2D(x, y) for x, y in stored[0]), stored[1])
