"""Single-rig Gymnasium task in the shared forty-door MuJoCo campus."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import radians
from pathlib import Path
from typing import Any, Literal, cast

from trailer_docking.core.config import (
    load_dock_configuration,
    load_vehicle_configuration,
)
from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.state import Point2D, Pose2D, VehicleState, wrap_angle
from trailer_docking.environments.docking_env import REPOSITORY_ROOT, TrailerDockingEnv
from trailer_docking.environments.rendering import DockingRenderer
from trailer_docking.environments.task import default_start_pose, evaluate_task
from trailer_docking.evaluation.scenarios import assembled_start
from trailer_docking.paths.kinematic_planner import (
    DEFAULT_SETTINGS,
    KinematicPlanningError,
    plan_kinematic_route,
)
from trailer_docking.paths.reference import ReferencePath
from trailer_docking.simulators.mujoco.builder import dock_physical_walls
from trailer_docking.simulators.mujoco.service_center_campus import CampusServiceCenter
from trailer_docking.visualization.topdown import TopDownView

CONFIGS = REPOSITORY_ROOT / "configs"
CAMPUS_LAYOUT = CONFIGS / "environments/ltl_service_center_40_v1.yaml"
CAMPUS_TASK = CONFIGS / "environments/service_center_campus_maneuver_v1.yaml"
CAMPUS_DOCK = CONFIGS / "environments/service_center_dock_v1.yaml"
CAMPUS_VEHICLE = CONFIGS / "vehicles/full_size_semitrailer_v1.yaml"
StartTail = tuple[float, float, float, float]


class CampusDockingEnv(TrailerDockingEnv):
    """Train one rig with a signed-speed action and a collision-checked route.

    Public start poses use site coordinates and degrees. Observations, paths
    and shared task state use the assigned door frame and radians.
    """

    def __init__(
        self,
        *,
        door: int | None = None,
        start_tail: StartTail | None = None,
        render_mode: Literal["human", "rgb_array"] | None = None,
        task_path: str | Path = CAMPUS_TASK,
        assigned_doors: tuple[int, ...] = (),
    ) -> None:
        self.campus = CampusServiceCenter.load(CAMPUS_LAYOUT, door)
        self.assigned_doors = tuple(
            sorted(set((*assigned_doors, self.campus.target_door)))
        )
        self.start_tail = start_tail
        vehicle = load_vehicle_configuration(CAMPUS_VEHICLE)
        dock = load_dock_configuration(CAMPUS_DOCK)
        self.campus_obstacles = self.campus.obstacles(vehicle, dock)
        # Match the original campus's physical side walls. The legacy 2D dock
        # ID instead supplies a synthetic one-sided facade for its own yard.
        walls = tuple(
            self.campus.reframe_obstacle(box, replace(self.campus, target_door=number))
            for number in self.assigned_doors
            for box in dock_physical_walls(dock)
        )
        # Include physical bay walls as ordinary boxes so planner, safety
        # checks and the fleet's MuJoCo model see the same footprint list.
        dock = replace(dock, geometry=replace(dock.geometry, walls_enabled=False))
        self._route_cache: tuple[VehicleState, ReferencePath] | None = None
        super().__init__(
            vehicle=vehicle,
            dock=dock,
            task_path=task_path,
            action_mode="maneuver",
            obstacles=self.campus_obstacles + walls,
            render_mode=render_mode,
            scale_goal_by_workspace=True,
        )

    def _workspace_bounds(self, pose: Pose2D) -> tuple[Bounds1D, Bounds1D]:
        return self.campus.bounds()

    def _start_from_options(
        self, options: Mapping[str, Any]
    ) -> tuple[Pose2D, float, float]:
        if options.keys() - {"start_tail"}:
            raise ValueError("campus reset options support only 'start_tail'")
        start = options.get("start_tail", self.start_tail)
        if start is None:
            return (
                default_start_pose(self.vehicle, self.dock.geometry, self.settings),
                0.0,
                0.0,
            )
        x, y, yaw_deg, hitch_deg = start
        tail = self.campus.to_dock(Point2D(x, y))
        hitch = radians(hitch_deg)
        if not abs(hitch) <= self.vehicle.limits.articulation_soft_abs_max:
            raise ValueError("start articulation exceeds the soft limit")
        yaw = wrap_angle(radians(yaw_deg) - self.campus.frame_yaw)
        tractor, trailer_yaw = assembled_start(self.vehicle.geometry, tail, yaw, hitch)
        # Resolve the route before the base reset commits a new plant state.
        # A rejected start leaves the previous episode available to the caller.
        self._build_path(self.vehicle.geometry.assembled_state(tractor, trailer_yaw))
        return tractor, trailer_yaw, 0.0

    def _build_path(self, state: VehicleState) -> ReferencePath:
        if self._route_cache is not None and state == self._route_cache[0]:
            return self._route_cache[1]
        bounds = self.campus.bounds()
        status = evaluate_task(
            state, self.vehicle, self.dock.geometry, *bounds, self.obstacles
        )
        if status.reason is not None:
            raise ValueError(f"invalid campus start: {status.reason}")
        settings = replace(DEFAULT_SETTINGS, start_join_fraction=0.5)
        for candidate in (
            settings,
            replace(settings, heuristic_weight=6.0),
            DEFAULT_SETTINGS,
        ):
            try:
                route = plan_kinematic_route(
                    self.vehicle.geometry,
                    self.dock.geometry,
                    state,
                    self.obstacles,
                    bounds=bounds,
                    limits_steering=self.vehicle.limits.steering_angle_abs_max,
                    limits_articulation=self.vehicle.limits.articulation_soft_abs_max,
                    settings=candidate,
                )
            except KinematicPlanningError as error:
                last_error = error
            else:
                self._route_cache = state, route.path
                return route.path
        raise last_error

    def _info(self) -> dict[str, Any]:
        return {
            **super()._info(),
            "campus_id": self.campus.specification_id,
            "dock_door": self.campus.target_door,
        }

    def _make_renderer(self) -> DockingRenderer:
        from matplotlib.patches import Polygon

        view = TopDownView(
            self.vehicle, rotate_for_landscape=self.render_mode == "human"
        )
        view.axes.set_facecolor("#d8dde1")
        for box in self.campus_obstacles:
            view.axes.add_patch(
                Polygon(
                    [view.display_xy(p) for p in box.polygon()],
                    facecolor="#626d76",
                    edgecolor="#444c53",
                    linewidth=0.4,
                )
            )
        bay = self.dock.geometry
        for number in range(1, self.campus.doors + 1):
            x, y, side = self.campus.door_frame(number)
            half = bay.interior_width / 2
            corners = [
                self.campus.to_dock(Point2D(x + side * depth, y + lateral))
                for depth, lateral in (
                    (0, -half),
                    (bay.interior_depth, -half),
                    (bay.interior_depth, half),
                    (0, half),
                )
            ]
            occupied = number in self.campus.occupied_doors
            active = number in self.assigned_doors
            color = "#25894d" if active else "#753b26" if occupied else "#777444"
            view.axes.add_patch(
                Polygon(
                    [view.display_xy(p) for p in corners],
                    edgecolor=color,
                    facecolor="#9adea7" if active else "none",
                    linewidth=0.65,
                )
            )
            label = self.campus.to_dock(Point2D(x + side * 1.8, y))
            view.axes.text(
                *view.display_xy(label),
                f"{number:02d}",
                ha="center",
                va="center",
                fontsize=5,
                color=color,
            )
        return DockingRenderer(
            self.vehicle,
            self.dock,
            self.path,
            cast(Literal["human", "rgb_array"], self.render_mode),
            *self.campus.bounds(),
            self.controller_label,
            view=view,
            title=f"40-door campus · assigned door {self.campus.target_door:02d}",
        )
