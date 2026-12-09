"""Tracking rewards shared by the docking task and the reward plot."""

from math import exp

from trailer_docking.core.config import DockingTaskConfiguration


def gaussian_tracking_reward(
    weights: tuple[float, ...],
    tractor_heading: float,
    trailer_heading: float,
    lateral_error: float,
) -> float:
    """Evaluate the three-error Gaussian with a diagonal weight matrix."""

    return exp(
        -sum(
            weight * error**2
            for weight, error in zip(
                weights, (tractor_heading, trailer_heading, lateral_error), strict=True
            )
        )
    )


def lateral_deviation_cost(
    settings: DockingTaskConfiguration, lateral_error: float, dock_width: float
) -> float:
    """Return the nonnegative per-step cost of the trailer tail's deviation."""

    error = abs(lateral_error)
    scale = settings.progress_tracking_scale
    knee = settings.lateral_quadratic_until_m
    if knee is not None:
        assert scale is not None
        # The linear tail matches the value and derivative of the quadratic.
        core = min(error, knee)
        tail = max(0.0, error - knee)
        return settings.reward_lateral_error * (core**2 + 2.0 * knee * tail) / scale**2
    if settings.balanced_tracking:
        assert scale is not None
        return settings.reward_lateral_error * (
            1.0 - 1.0 / (1.0 + (error / scale) ** 2)
        )
    return settings.reward_lateral_error * (error / max(dock_width, 1.0)) ** 2


def dock_position_cost(settings: DockingTaskConfiguration, distance: float) -> float:
    """Return the quadratic per-step cost of rear-point distance to the target."""

    return settings.reward_dock_position_error * distance**2
