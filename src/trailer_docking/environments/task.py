"""Shared reverse-docking scenario, goal, and terminal-event definitions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, sin
from typing import TypedDict

from trailer_docking.core.config import (
    DockingTaskConfiguration,
    VehicleConfiguration,
    VehicleLimits,
)
from trailer_docking.core.geometry import Bounds1D, DockGeometry
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import Point2D, Pose2D, VehicleState, wrap_angle
from trailer_docking.safety.collision import (
    CollisionReport,
    trailer_inside_bay,
    vehicle_dock_collision,
    vehicle_inside_workspace,
    vehicle_obstacle_contacts,
)
from trailer_docking.safety.jackknife import ArticulationStatus, articulation_status


@dataclass(frozen=True, slots=True)
class DockingErrors:
    """Trailer docking-point and heading error in the dock frame."""

    longitudinal: float
    lateral: float
    trailer_yaw: float


@dataclass(frozen=True, slots=True)
class TaskStatus:
    """All independent success and terminal conditions for one state."""

    success: bool
    collision: CollisionReport
    articulation: ArticulationStatus
    out_of_bounds: bool
    trailer_completely_inside: bool
    errors: DockingErrors

    @property
    def terminated(self) -> bool:
        return (
            self.success
            or self.collision.collided
            or self.articulation.jackknifed
            or self.out_of_bounds
        )

    @property
    def reason(self) -> str | None:
        if self.success:
            return "success"
        if self.collision.collided:
            return "collision"
        if self.articulation.jackknifed:
            return "jackknife"
        if self.out_of_bounds:
            return "out_of_bounds"
        return None


def aligned_pose_for_docking_point(
    vehicle: VehicleConfiguration, docking_point: Point2D, yaw: float = 0.0
) -> Pose2D:
    """Tractor pose for an aligned assembly with a requested trailer rear point."""

    heading = wrap_angle(yaw)
    trailer_axle_x = docking_point.x + vehicle.trailer.rear_overhang * cos(heading)
    trailer_axle_y = docking_point.y + vehicle.trailer.rear_overhang * sin(heading)
    hitch_x = trailer_axle_x + vehicle.trailer.hitch_to_axle * cos(heading)
    hitch_y = trailer_axle_y + vehicle.trailer.hitch_to_axle * sin(heading)
    tractor = vehicle.tractor
    offset_x = tractor.hitch_longitudinal * cos(heading) - tractor.hitch_lateral * sin(
        heading
    )
    offset_y = tractor.hitch_longitudinal * sin(heading) + tractor.hitch_lateral * cos(
        heading
    )
    return Pose2D(hitch_x - offset_x, hitch_y - offset_y, heading)


def default_start_pose(
    vehicle: VehicleConfiguration,
    dock: DockGeometry,
    settings: DockingTaskConfiguration,
) -> Pose2D:
    """Straight collision-free start outside the dock opening."""

    rear_point = Point2D(dock.interior_depth + settings.start_standoff, 0.0)
    return aligned_pose_for_docking_point(vehicle, rear_point)


NOSE_CLEARANCE = 0.5
"""Room kept ahead of the tractor nose at the start pose.  With the nominal
tractor (nose 2.5 m ahead of its rear axle) and 3.0 m of front padding this
gives exactly the bound the task has always used."""


def workspace_bounds(
    start_pose: Pose2D,
    dock: DockGeometry,
    settings: DockingTaskConfiguration,
    vehicle: VehicleConfiguration | None = None,
) -> tuple[Bounds1D, Bounds1D]:
    """Finite operating region used for out-of-bounds termination.

    The outward bound is measured from the start pose.  When *vehicle* is
    given it is never closer than ``NOSE_CLEARANCE`` ahead of the tractor
    nose, so a longer tractor does not begin an episode out of bounds.
    """

    padding = settings.workspace_front_padding
    if vehicle is not None:
        padding = max(padding, vehicle.tractor.footprint_x.maximum + NOSE_CLEARANCE)
    outward_maximum = (
        settings.workspace_outward_limit
        if settings.workspace_outward_limit is not None
        else max(start_pose.x, dock.interior_depth) + padding
    )
    return (
        Bounds1D(
            -settings.workspace_rear_padding,
            outward_maximum,
        ),
        Bounds1D(
            -settings.workspace_lateral_half_width,
            settings.workspace_lateral_half_width,
        ),
    )


class RouteOptions(TypedDict):
    """What a route planner may need to know about the task."""

    limits: VehicleLimits
    bounds: tuple[Bounds1D, Bounds1D]


def route_options(
    vehicle: VehicleConfiguration,
    dock: DockGeometry,
    settings: DockingTaskConfiguration,
    start_pose: Pose2D,
) -> RouteOptions:
    """Keyword arguments that tell a route planner about this task.

    The kinematic planner keeps the vehicle inside the workspace and inside
    its steering and articulation limits; pass this to
    :func:`trailer_docking.paths.planners.plan_reference`.
    """

    return {
        "limits": vehicle.limits,
        "bounds": workspace_bounds(start_pose, dock, settings, vehicle),
    }


def docking_errors(
    state: VehicleState, vehicle: VehicleConfiguration, dock: DockGeometry
) -> DockingErrors:
    """Evaluate the frozen target at the trailer rear-face docking point."""

    point = vehicle.trailer.rear_face(state.trailer_pose)
    return DockingErrors(
        longitudinal=point.x - dock.target_position.x,
        lateral=point.y - dock.target_position.y,
        trailer_yaw=wrap_angle(state.trailer_pose.yaw - dock.target_trailer_yaw),
    )


def evaluate_task(
    state: VehicleState,
    vehicle: VehicleConfiguration,
    dock: DockGeometry,
    x_bounds: Bounds1D,
    y_bounds: Bounds1D,
    obstacles: Sequence[Obstacle] = (),
) -> TaskStatus:
    """Evaluate collision, jackknife, boundary, and docking success separately.

    Touching a static obstacle is a collision exactly like touching a dock
    wall; the report names the obstacle.
    """

    errors = docking_errors(state, vehicle, dock)
    collision = vehicle_dock_collision(state, vehicle.geometry, dock)
    if obstacles:
        collision = CollisionReport(
            collision.contacts
            + vehicle_obstacle_contacts(state, vehicle.geometry, obstacles)
        )
    articulation = articulation_status(state, vehicle.limits)
    inside = trailer_inside_bay(state, vehicle.geometry, dock)
    out = not vehicle_inside_workspace(state, vehicle.geometry, x_bounds, y_bounds)
    within_pose = (
        abs(errors.longitudinal) <= dock.longitudinal_tolerance
        and abs(errors.lateral) <= dock.lateral_tolerance
        and abs(errors.trailer_yaw) <= dock.trailer_yaw_tolerance
    )
    success = (
        within_pose
        and (not dock.require_no_collision or not collision.collided)
        and (
            not dock.require_articulation_below_hard_limit
            or not articulation.jackknifed
        )
        and (not dock.require_complete_trailer_inside_bay or inside)
    )
    return TaskStatus(success, collision, articulation, out, inside, errors)
