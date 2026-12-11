"""Build bounded trajectory-relative observations for NMPC and PPO."""

from __future__ import annotations

from collections.abc import Sequence
from math import cos, sin

import numpy as np
from numpy.typing import NDArray

from trailer_docking.core.config import VehicleConfiguration
from trailer_docking.core.geometry import DockGeometry
from trailer_docking.core.state import VehicleState
from trailer_docking.paths.reference import ReferencePath
from trailer_docking.paths.tracking import TrackingState

FloatArray = NDArray[np.float32]


def _clip(value: float) -> float:
    return min(max(value, -1.0), 1.0)


class ObservationBuilder:
    """Stable, normalized observation schema with local preview coordinates."""

    def __init__(
        self,
        vehicle: VehicleConfiguration,
        dock: DockGeometry,
        path: ReferencePath,
        preview_distances: tuple[float, ...],
        *,
        goal_position_scale: tuple[float, float] | None = None,
        route_features: bool = False,
        range_names: tuple[str, ...] = (),
        range_scale: float = 1.0,
        lateral_scale: float = 0.0,
        distance_scale: float = 0.0,
    ) -> None:
        if not preview_distances:
            raise ValueError("at least one preview distance is required")
        self.vehicle = vehicle
        self.dock = dock
        self.path = path
        self.preview_distances = preview_distances
        self.goal_position_scale = goal_position_scale
        if lateral_scale < 0.0 or distance_scale < 0.0:
            raise ValueError("observation scales cannot be negative")
        # Fixed metric scales keep centimetre-level errors visible on long
        # routes; zero keeps the original bay-width and route-length scaling.
        self.lateral_scale = float(lateral_scale)
        self.distance_scale = float(distance_scale)
        preview_names = tuple(
            name
            for index in range(len(preview_distances))
            for name in (f"preview_{index}_x", f"preview_{index}_y")
        )
        # Appended only when asked for, so the original observation layout
        # and every policy trained on it are unaffected.
        route_names = ("route_direction", "distance_to_cusp") if route_features else ()
        self.route_features = route_features
        self.range_names = tuple(range_names)
        if not range_scale > 0.0:
            raise ValueError("range_scale must be positive")
        self.range_scale = float(range_scale)
        self.names = (
            "lateral_error",
            "trailer_heading_sin",
            "trailer_heading_cos",
            "tractor_heading_sin",
            "tractor_heading_cos",
            "articulation",
            "articulation_rate",
            "steering_angle",
            "steering_rate",
            "longitudinal_speed",
            "remaining_distance",
            "goal_longitudinal_error",
            "goal_lateral_error",
            "goal_heading_sin",
            "goal_heading_cos",
            *preview_names,
            *route_names,
            *self.range_names,
        )
        path_features = {
            *route_names,
            "lateral_error",
            "trailer_heading_sin",
            "trailer_heading_cos",
            "tractor_heading_sin",
            "tractor_heading_cos",
            "remaining_distance",
            *preview_names,
        }
        self.path_feature_indices = [
            index for index, name in enumerate(self.names) if name in path_features
        ]

    @property
    def shape(self) -> tuple[int]:
        return (len(self.names),)

    def build(
        self,
        state: VehicleState,
        tracking: TrackingState,
        goal_longitudinal_error: float,
        goal_lateral_error: float,
        goal_yaw_error: float,
        ranges: Sequence[float] = (),
    ) -> FloatArray:
        """Return finite float32 values clipped to the declared ``[-1, 1]`` box.

        *ranges* are the range readings in metres, one per name given at
        construction.  A reading is mapped to ``[-1, 1]`` with ``-1`` at
        contact and ``+1`` at or beyond the range scale.
        """

        limits = self.vehicle.limits
        lateral_scale = max(self.dock.interior_width, 1.0)
        path_scale = max(self.path.length, 1.0)
        goal_x_scale, goal_y_scale = self.goal_position_scale or (
            path_scale,
            lateral_scale,
        )
        preview_x_scale, preview_y_scale = path_scale, lateral_scale
        if self.lateral_scale > 0.0:
            lateral_scale = goal_y_scale = self.lateral_scale
        if self.distance_scale > 0.0:
            path_scale = goal_x_scale = self.distance_scale
            preview_x_scale = preview_y_scale = self.distance_scale
        speed_scale = max(limits.forward_speed_max, limits.reverse_speed_abs_max)
        values = [
            _clip(tracking.lateral_error / lateral_scale),
            sin(tracking.trailer_heading_error),
            cos(tracking.trailer_heading_error),
            sin(tracking.tractor_heading_error),
            cos(tracking.tractor_heading_error),
            _clip(state.articulation_angle / limits.articulation_hard_abs_max),
            _clip(state.articulation_rate),
            _clip(state.steering_angle / limits.steering_angle_abs_max),
            _clip(state.steering_rate / limits.steering_rate_abs_max),
            _clip(state.longitudinal_speed / speed_scale),
            _clip(tracking.distance_to_goal / path_scale),
            _clip(goal_longitudinal_error / goal_x_scale),
            _clip(goal_lateral_error / goal_y_scale),
            sin(goal_yaw_error),
            cos(goal_yaw_error),
        ]
        for point in tracking.preview_points_trailer_frame:
            values.extend(
                (_clip(point.x / preview_x_scale), _clip(point.y / preview_y_scale))
            )
        if self.route_features:
            ahead = tracking.distance_to_cusp
            values.append(float(tracking.direction))
            values.append(1.0 if ahead is None else _clip(ahead / path_scale))
        if len(ranges) != len(self.range_names):
            raise ValueError("one range reading is required per range name")
        values.extend(
            _clip(2.0 * reading / self.range_scale - 1.0) for reading in ranges
        )
        result = np.asarray(values, dtype=np.float32)
        if result.shape != self.shape or not np.isfinite(result).all():
            raise RuntimeError("observation builder produced an invalid vector")
        return result
