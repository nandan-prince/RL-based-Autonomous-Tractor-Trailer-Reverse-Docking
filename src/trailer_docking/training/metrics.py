"""Episode diagnostics shared by training and deterministic replays."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from math import degrees, hypot, radians
from typing import Any


@dataclass(frozen=True, slots=True)
class EpisodeDiagnostics:
    final_dock_distance_m: float
    final_dock_lateral_error_m: float
    final_dock_heading_error_deg: float
    closest_dock_distance_m: float
    closest_aligned_dock_distance_m: float | None
    path_mae_m: float
    arc_mae_m: float | None
    straight_mae_m: float | None
    tractor_heading_mae_deg: float
    trailer_heading_mae_deg: float
    arc_steps: int
    straight_steps: int
    drifted: bool
    recovered: bool
    max_articulation_deg: float
    reward_terms: dict[str, float]
    positive_reward_terms: dict[str, float]
    negative_reward_terms: dict[str, float]
    final_tractor_dock_heading_error_deg: float | None = None
    full_rig_success: bool | None = None

    def csv_row(self) -> dict[str, Any]:
        row = asdict(self)
        for key in ("reward_terms", "positive_reward_terms", "negative_reward_terms"):
            row[key] = json.dumps(row[key], sort_keys=True)
        return row


DIAGNOSTIC_COLUMNS = tuple(field.name for field in fields(EpisodeDiagnostics))


class EpisodeMetrics:
    """Accumulate observed states with constant memory per episode."""

    def __init__(self, straight_length: float | None, *, arc: bool) -> None:
        self._straight_length = straight_length
        self._arc = arc
        self._closest = float("inf")
        self._aligned: float | None = None
        self._max_articulation = 0.0
        self._abs_error = self._arc_error = self._straight_error = 0.0
        self._tractor_heading_error = self._trailer_heading_error = 0.0
        self._steps = self._arc_steps = self._straight_steps = 0
        self._drifted = self._recovered = False
        self._reward_terms: Counter[str] = Counter()
        self._positive_reward: Counter[str] = Counter()
        self._negative_reward: Counter[str] = Counter()

    def observe(
        self, info: dict[str, Any], lateral_error: float, articulation: float
    ) -> None:
        longitudinal = info["docking_error_longitudinal"]
        distance = hypot(longitudinal, info["docking_error_lateral"])
        self._closest = min(self._closest, distance)
        self._max_articulation = max(self._max_articulation, abs(articulation))
        if (
            abs(info["docking_error_yaw"]) <= radians(15)
            and abs(articulation) <= radians(20)
            and not (info["collision"] or info["out_of_bounds"] or info["jackknifed"])
            and (self._aligned is None or distance < self._aligned)
        ):
            self._aligned = distance

        error = abs(lateral_error)
        self._abs_error += error
        self._tractor_heading_error += abs(info["path_tractor_heading_error_rad"])
        self._trailer_heading_error += abs(info["path_trailer_heading_error_rad"])
        self._steps += 1
        if self._straight_length is not None:
            if self._arc and info["path_progress"] > self._straight_length:
                self._arc_error += error
                self._arc_steps += 1
            elif 0.0 <= longitudinal <= self._straight_length:
                self._straight_error += error
                self._straight_steps += 1
        self._drifted = self._drifted or error > 0.5
        self._recovered = self._recovered or (self._drifted and error <= 0.3)
        for name, value in info["reward_terms"].items():
            self._reward_terms[name] += value
            if value > 0:
                self._positive_reward[name] += value
            elif value < 0:
                self._negative_reward[name] += value

    def finish(self, info: dict[str, Any]) -> EpisodeDiagnostics:
        longitudinal = info["docking_error_longitudinal"]
        lateral = info["docking_error_lateral"]
        tractor_heading = info.get("tractor_dock_heading_error_rad")
        return EpisodeDiagnostics(
            final_dock_distance_m=hypot(longitudinal, lateral),
            final_dock_lateral_error_m=lateral,
            final_dock_heading_error_deg=degrees(info["docking_error_yaw"]),
            closest_dock_distance_m=self._closest,
            closest_aligned_dock_distance_m=self._aligned,
            path_mae_m=self._abs_error / self._steps,
            arc_mae_m=self._arc_error / self._arc_steps if self._arc_steps else None,
            straight_mae_m=(
                self._straight_error / self._straight_steps
                if self._straight_steps
                else None
            ),
            tractor_heading_mae_deg=degrees(self._tractor_heading_error / self._steps),
            trailer_heading_mae_deg=degrees(self._trailer_heading_error / self._steps),
            arc_steps=self._arc_steps,
            straight_steps=self._straight_steps,
            drifted=self._drifted,
            recovered=self._recovered,
            max_articulation_deg=degrees(self._max_articulation),
            reward_terms=dict(self._reward_terms),
            positive_reward_terms=dict(self._positive_reward),
            negative_reward_terms=dict(self._negative_reward),
            final_tractor_dock_heading_error_deg=(
                None if tractor_heading is None else degrees(tractor_heading)
            ),
            full_rig_success=info.get("full_rig_success"),
        )
