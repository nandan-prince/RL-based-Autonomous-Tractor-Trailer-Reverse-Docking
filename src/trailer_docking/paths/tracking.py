"""Path-relative state used by rewards, observations, and controllers."""

from __future__ import annotations

from dataclasses import dataclass

from trailer_docking.core.geometry import world_to_local
from trailer_docking.core.state import Point2D, Pose2D, VehicleState, wrap_angle
from trailer_docking.paths.reference import PathSample, ReferencePath


@dataclass(frozen=True, slots=True)
class TrackingState:
    """Errors at the trailer docking point and local preview coordinates."""

    progress: float
    distance_to_goal: float
    lateral_error: float
    trailer_heading_error: float
    tractor_heading_error: float
    preview_samples: tuple[PathSample, ...]
    preview_points_trailer_frame: tuple[Point2D, ...]
    direction: int = -1
    """Driving direction of the route at this point: ``-1`` reverse, ``+1``
    forward."""
    distance_to_cusp: float | None = None
    """Distance to the next change of direction, if the route has one ahead."""


def tracking_state(
    state: VehicleState,
    path: ReferencePath,
    docking_point: Point2D,
    preview_distances: tuple[float, ...],
    *,
    near_progress: float | None = None,
    window: float | None = None,
    max_progress: float | None = None,
    min_progress: float | None = None,
) -> TrackingState:
    """Calculate the complete path-relative state for one vehicle state.

    *near_progress* and *window* confine the projection to the part of the
    path around the previous progress; see :meth:`ReferencePath.nearest`.
    """

    if not isinstance(state, VehicleState):
        raise TypeError("state must be VehicleState")
    if not isinstance(path, ReferencePath):
        raise TypeError("path must be ReferencePath")
    if not isinstance(docking_point, Point2D):
        raise TypeError("docking_point must be Point2D")
    nearest = path.nearest(
        docking_point,
        near_progress=near_progress,
        window=window,
        max_progress=max_progress,
        min_progress=min_progress,
    )
    previews = path.previews(nearest.sample.progress, preview_distances)
    docking_frame = Pose2D(docking_point.x, docking_point.y, state.trailer_pose.yaw)
    local = tuple(world_to_local(sample.point, docking_frame) for sample in previews)
    heading = nearest.sample.heading
    return TrackingState(
        progress=nearest.sample.progress,
        distance_to_goal=nearest.sample.progress,
        lateral_error=nearest.signed_lateral_error,
        trailer_heading_error=wrap_angle(state.trailer_pose.yaw - heading),
        tractor_heading_error=wrap_angle(state.tractor_pose.yaw - heading),
        preview_samples=previews,
        preview_points_trailer_frame=local,
        direction=nearest.sample.direction,
        distance_to_cusp=path.distance_to_cusp(nearest.sample.progress),
    )
