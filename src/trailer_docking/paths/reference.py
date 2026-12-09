"""Immutable polyline reference paths with arc-length interpolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, hypot, isfinite, pi
from numbers import Real

from trailer_docking.core.state import Point2D


class ReferencePathError(ValueError):
    """Raised when a reference path or query is invalid."""


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ReferencePathError(f"{name} must be a real number")
    result = float(value)
    if not isfinite(result):
        raise ReferencePathError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class PathSample:
    """A point and nominal vehicle heading at arc-length ``progress``.

    ``direction`` is the driving direction of the segment the sample lies on:
    ``-1`` reverse (the default for every legacy path) or ``+1`` forward.
    """

    point: Point2D
    heading: float
    progress: float
    direction: int = -1


@dataclass(frozen=True, slots=True)
class NearestPathPoint:
    """Orthogonal polyline projection of a query point."""

    sample: PathSample
    signed_lateral_error: float
    distance: float
    segment_index: int


@dataclass(frozen=True, slots=True)
class ReferencePath:
    """Non-degenerate polyline ordered in nominal vehicle-heading direction.

    Reverse docking traverses this path toward decreasing progress.  Ordering
    the nominal straight path from the dock target outward preserves a zero
    vehicle heading while the vehicle moves with negative speed.

    ``directions`` optionally gives each segment's driving direction, ``-1``
    reverse or ``+1`` forward; empty means every segment is driven in reverse,
    which is what every geometric planner produces.  The vehicle always
    travels toward decreasing progress.  On a reverse segment its heading is
    the segment's tangent (goal side to start side); on a forward segment it
    faces the way it travels, so its heading is the opposite of the tangent.
    A change of direction between two segments is a cusp, where the vehicle
    stops and changes gear.
    """

    points: tuple[Point2D, ...]
    directions: tuple[int, ...] = ()
    # Derived once: a path is immutable and these are read every control step.
    _segment_lengths: tuple[float, ...] = field(
        init=False, repr=False, compare=False, default=()
    )
    _cumulative_lengths: tuple[float, ...] = field(
        init=False, repr=False, compare=False, default=()
    )

    def __post_init__(self) -> None:
        if self.directions:
            if len(self.directions) != len(self.points) - 1:
                raise ReferencePathError("directions needs one entry per path segment")
            if any(value not in (-1, 1) for value in self.directions):
                raise ReferencePathError("a segment direction must be -1 or +1")
        if len(self.points) < 2:
            raise ReferencePathError("a reference path needs at least two points")
        if not all(isinstance(point, Point2D) for point in self.points):
            raise ReferencePathError("reference path entries must be Point2D")
        if any(
            first == second
            for first, second in zip(self.points, self.points[1:], strict=False)
        ):
            raise ReferencePathError("consecutive path points must be distinct")
        lengths = tuple(
            hypot(second.x - first.x, second.y - first.y)
            for first, second in zip(self.points, self.points[1:], strict=False)
        )
        cumulative = [0.0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        object.__setattr__(self, "_segment_lengths", lengths)
        object.__setattr__(self, "_cumulative_lengths", tuple(cumulative))

    @property
    def segment_lengths(self) -> tuple[float, ...]:
        return self._segment_lengths

    @property
    def cumulative_lengths(self) -> tuple[float, ...]:
        return self._cumulative_lengths

    @property
    def length(self) -> float:
        return self.cumulative_lengths[-1]

    def direction(self, segment_index: int) -> int:
        """Driving direction of one segment: ``-1`` reverse, ``+1`` forward."""

        return self.directions[segment_index] if self.directions else -1

    def _heading(self, segment_index: int) -> float:
        first, second = self.points[segment_index], self.points[segment_index + 1]
        tangent = atan2(second.y - first.y, second.x - first.x)
        if self.direction(segment_index) == -1:
            return tangent
        return atan2(first.y - second.y, first.x - second.x) if tangent else pi

    @property
    def cusp_progresses(self) -> tuple[float, ...]:
        """Arc lengths at which the driving direction changes."""

        if not self.directions:
            return ()
        cumulative = self.cumulative_lengths
        return tuple(
            cumulative[index + 1]
            for index in range(len(self.directions) - 1)
            if self.directions[index] != self.directions[index + 1]
        )

    def distance_to_cusp(self, progress: float) -> float | None:
        """Distance still to drive before the next change of direction.

        ``None`` when the rest of the route toward the goal is one direction.
        """

        ahead = [value for value in self.cusp_progresses if value < progress - 1e-9]
        return progress - max(ahead) if ahead else None

    def sample(self, progress: float) -> PathSample:
        """Interpolate at arc length, clamping outside the path endpoints."""

        requested = _number(progress, "progress")
        value = min(max(requested, 0.0), self.length)
        cumulative = self.cumulative_lengths
        lengths = self.segment_lengths
        index = len(lengths) - 1
        for candidate, end in enumerate(cumulative[1:]):
            if value <= end:
                index = candidate
                break
        first, second = self.points[index], self.points[index + 1]
        ratio = (value - cumulative[index]) / lengths[index]
        return PathSample(
            point=Point2D(
                first.x + ratio * (second.x - first.x),
                first.y + ratio * (second.y - first.y),
            ),
            heading=self._heading(index),
            progress=value,
            direction=self.direction(index),
        )

    def nearest(
        self,
        point: Point2D,
        *,
        near_progress: float | None = None,
        window: float | None = None,
        max_progress: float | None = None,
        min_progress: float | None = None,
    ) -> NearestPathPoint:
        """Return the nearest projection and signed lateral error.

        The search is global by default.  With *near_progress* and *window*
        only the part of the path within *window* metres of that arc length
        is considered.  A route with cusps passes close to itself, so a
        tracker must follow its own progress instead of jumping to whichever
        leg happens to be closest.  *max_progress* additionally excludes the
        part of the path beyond that arc length: at a change of direction the
        two legs leave the cusp side by side, and a vehicle that has reached
        the cusp must be located on the leg it is about to drive, not on the
        one it has finished.  *min_progress* excludes the part of the path
        before that arc length, so a vehicle approaching a change of
        direction cannot be located on the leg that follows it before it
        has reached the cusp.

        The lateral error is signed about the vehicle's nominal heading:
        positive when the point lies to the left of a vehicle on the path.
        """

        if not isinstance(point, Point2D):
            raise ReferencePathError("query must be Point2D")
        cumulative = self.cumulative_lengths
        low, high = 0.0, self.length
        if near_progress is not None and window is not None:
            centre = min(max(_number(near_progress, "near_progress"), 0.0), high)
            span = _number(window, "window")
            if span <= 0.0:
                raise ReferencePathError("window must be positive")
            low, high = max(centre - span, 0.0), min(centre + span, high)
        if max_progress is not None:
            high = min(high, max(_number(max_progress, "max_progress"), 0.0))
            low = min(low, high)
        if min_progress is not None:
            low = max(low, min(_number(min_progress, "min_progress"), self.length))
            high = max(high, low)
        best: NearestPathPoint | None = None
        for index, (first, second) in enumerate(
            zip(self.points, self.points[1:], strict=False)
        ):
            if cumulative[index + 1] < low or cumulative[index] > high:
                continue
            if max_progress is not None and cumulative[index] >= high > 0.0:
                # A leg that only touches the limit at its first point is
                # the one already finished.
                continue
            dx, dy = second.x - first.x, second.y - first.y
            squared = dx * dx + dy * dy
            projection = ((point.x - first.x) * dx + (point.y - first.y) * dy) / squared
            length = self.segment_lengths[index]
            ratio = min(
                max(projection, (low - cumulative[index]) / length, 0.0),
                (high - cumulative[index]) / length,
                1.0,
            )
            projected = Point2D(first.x + ratio * dx, first.y + ratio * dy)
            error_x, error_y = point.x - projected.x, point.y - projected.y
            distance = hypot(error_x, error_y)
            direction = self.direction(index)
            # The tangent runs goal to start.  A forward-driven vehicle faces
            # the other way, so its left is the tangent's right.
            signed = -direction * (dx * error_y - dy * error_x) / length
            candidate = NearestPathPoint(
                sample=PathSample(
                    projected,
                    self._heading(index),
                    cumulative[index] + ratio * length,
                    direction,
                ),
                signed_lateral_error=signed,
                distance=distance,
                segment_index=index,
            )
            if best is None or candidate.distance < best.distance:
                best = candidate
        if best is None:  # pragma: no cover - constructor guarantees a segment
            raise AssertionError("reference path has no segments")
        return best

    def previews(
        self, progress: float, distances: tuple[float, ...]
    ) -> tuple[PathSample, ...]:
        """Sample distances toward the docking goal (decreasing progress)."""

        current = _number(progress, "progress")
        checked: list[float] = []
        for distance in distances:
            value = _number(distance, "preview distance")
            if value < 0.0:
                raise ReferencePathError("preview distances cannot be negative")
            checked.append(value)
        return tuple(self.sample(current - distance) for distance in checked)
