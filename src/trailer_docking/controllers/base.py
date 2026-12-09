"""Shared controller contract for deterministic, optimization, and RL policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from trailer_docking.core.config import VehicleConfiguration
from trailer_docking.core.state import VehicleState
from trailer_docking.observations import FloatArray
from trailer_docking.paths import ReferencePath, TrackingState

ControllerAction = NDArray[np.float32]


class ControllerError(RuntimeError):
    """Raised when a controller cannot produce a valid environment action."""


@dataclass(frozen=True, slots=True)
class ControllerContext:
    """Identical per-step information available to all controller adapters.

    PPO adapters should normally consume only ``observation``. Model-based
    controllers may additionally use the shared state, path, and tracking
    values. The resulting environment action is identical for every method.
    """

    observation: FloatArray
    state: VehicleState
    path: ReferencePath
    tracking: TrackingState
    vehicle: VehicleConfiguration
    step_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.observation, np.ndarray):
            raise TypeError("observation must be a numpy array")
        if self.observation.dtype != np.float32 or self.observation.ndim != 1:
            raise ValueError("observation must be a one-dimensional float32 array")
        if not np.all(np.isfinite(self.observation)):
            raise ValueError("observation must contain only finite values")
        if not isinstance(self.state, VehicleState):
            raise TypeError("state must be VehicleState")
        if not isinstance(self.path, ReferencePath):
            raise TypeError("path must be ReferencePath")
        if not isinstance(self.tracking, TrackingState):
            raise TypeError("tracking must be TrackingState")
        if not isinstance(self.vehicle, VehicleConfiguration):
            raise TypeError("vehicle must be VehicleConfiguration")
        if not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError("step_index must be a non-negative integer")


def normalized_steering_rate(
    steering_rate: float, vehicle: VehicleConfiguration
) -> ControllerAction:
    """Convert a physical steering rate to the shared one-element action."""

    maximum = vehicle.limits.steering_rate_abs_max
    normalized = float(np.clip(steering_rate / maximum, -1.0, 1.0))
    return np.array([normalized], dtype=np.float32)


def validate_controller_action(
    action: ControllerAction, size: int = 1
) -> ControllerAction:
    """Validate and defensively copy a normalized Gymnasium action.

    ``size`` is the number of action values the task expects: one (steering
    rate) for the fixed-reverse task, two (steering rate, speed) for the
    manoeuvre task.
    """

    candidate = np.asarray(action, dtype=np.float32)
    if candidate.shape != (size,) or not np.all(np.isfinite(candidate)):
        if size == 1:
            raise ControllerError("controller action must be one finite float32 value")
        raise ControllerError(
            f"controller action must be {size} finite float32 values; this task"
            " also commands the driving speed, which this controller does not"
            if candidate.shape == (1,)
            else f"controller action must be {size} finite float32 values"
        )
    if np.any(candidate < -1.0) or np.any(candidate > 1.0):
        raise ControllerError("controller action must lie in [-1, 1]")
    return candidate.copy()


@runtime_checkable
class Controller(Protocol):
    """Controller interface shared by LQR, NMPC, and PPO inference."""

    @property
    def name(self) -> str:
        """Stable method name for diagnostics and experiment manifests."""

    def reset(self) -> None:
        """Clear controller memory before a new episode."""

    def act(self, context: ControllerContext) -> ControllerAction:
        """Return one normalized steering-rate action."""


MANEUVER_CRUISE_FRACTION = 0.6
"""Reference speed of the classical manoeuvre controllers as a fraction of the
plant's forward or reverse speed limit."""
MANEUVER_APPROACH_SPEED = 0.15
"""Reference speed, in metres per second, kept right up to a change of
direction or the goal so the vehicle does not stall short of it."""


def leg_reference_speed(
    vehicle: VehicleConfiguration, direction: int, remaining: float
) -> float:
    """Signed reference speed with *remaining* metres left on the current leg.

    The magnitude is the cruise fraction of the speed limit for the driving
    direction, reduced near the end of the leg so the vehicle can stop there
    at half the plant's acceleration limit, and zero once the end is reached.
    The classical manoeuvre controllers share this one speed law.
    """

    limits = vehicle.limits
    if remaining <= 0.0:
        return 0.0
    cruise = MANEUVER_CRUISE_FRACTION * (
        limits.forward_speed_max if direction > 0 else limits.reverse_speed_abs_max
    )
    braking = 0.5 * limits.longitudinal_acceleration_abs_max
    magnitude = min(
        cruise, max((2.0 * braking * remaining) ** 0.5, MANEUVER_APPROACH_SPEED)
    )
    return float(direction * magnitude)


def maneuver_action(
    vehicle: VehicleConfiguration, steering_rate: float, target_speed: float
) -> ControllerAction:
    """Convert a physical steering rate and target speed to the two-element
    manoeuvre action."""

    limits = vehicle.limits
    scale = (
        limits.forward_speed_max
        if target_speed >= 0.0
        else limits.reverse_speed_abs_max
    )
    return np.array(
        [
            float(np.clip(steering_rate / limits.steering_rate_abs_max, -1.0, 1.0)),
            float(np.clip(target_speed / scale, -1.0, 1.0)),
        ],
        dtype=np.float32,
    )
