"""Gymnasium environment composed from the verified planar plant and task."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import degrees, exp, hypot, radians
from pathlib import Path
from typing import Any, Literal, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from trailer_docking.core.config import (
    DockConfiguration,
    DockingTaskConfiguration,
    VehicleConfiguration,
    load_dock_configuration,
    load_docking_task_configuration,
    load_vehicle_configuration,
)
from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import (
    Point2D,
    Pose2D,
    VehicleCommand,
    VehicleState,
    wrap_angle,
)
from trailer_docking.environments.rendering import DockingRenderer
from trailer_docking.environments.rewards import (
    dock_position_cost,
    gaussian_tracking_reward,
    lateral_deviation_cost,
)
from trailer_docking.environments.task import (
    DockingErrors,
    TaskStatus,
    default_start_pose,
    docking_errors,
    evaluate_task,
    route_options,
    workspace_bounds,
)
from trailer_docking.observations import FloatArray, ObservationBuilder
from trailer_docking.paths import ReferencePath, tracking_state
from trailer_docking.paths.planners import (
    DEFAULT_PLANNER,
    plan_reference,
    validate_planner,
)
from trailer_docking.paths.tracking import TrackingState
from trailer_docking.safety.clearance import RangeSensor, body_clearance
from trailer_docking.safety.collision import dock_wall_polygons
from trailer_docking.simulators.base import SimulatorBackend
from trailer_docking.simulators.kinematic import KinematicSimulator
from trailer_docking.simulators.kinematic.model import (
    KinematicInput,
    PlanarKinematicState,
)

ActionArray = NDArray[np.float32]
ActionMode = Literal["fixed_reverse", "teleop", "maneuver"]
ACTION_MODES: tuple[ActionMode, ...] = ("fixed_reverse", "teleop", "maneuver")
Backend = Literal["2d", "3d"]
BACKENDS: tuple[Backend, ...] = ("2d", "3d")

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VEHICLE_PATH = (
    REPOSITORY_ROOT / "configs" / "vehicles" / "compact_semitrailer_v1.yaml"
)
DEFAULT_DOCK_PATH = (
    REPOSITORY_ROOT / "configs" / "environments" / "nominal_dock_v1.yaml"
)
DEFAULT_TASK_PATH = (
    REPOSITORY_ROOT / "configs" / "environments" / "gymnasium_docking_v2.yaml"
)


TRACKING_WINDOW_FRACTION = 1.0
"""On a route with direction changes the vehicle is looked for within this
many trailer lengths of its previous position along the route."""
CUSP_TOLERANCE = 0.5
STALL_PROGRESS = 0.05
"""Metres of new route progress that reset the stall counter."""
"""A change of direction counts as reached once the vehicle's progress is
within this many metres of it; the vehicle is then tracked on the next leg."""
SPEED_DEADBAND = 0.02
"""Speeds below this many metres per second count as standing still when the
driving direction is compared with the route's."""


class TrailerDockingEnv(gym.Env[FloatArray, ActionArray]):
    """Low-speed reverse-docking task with auditable event and reward output.

    ``fixed_reverse`` is the research contract: one normalized steering-rate
    action and the configured fixed reverse speed. ``teleop`` adds normalized
    speed as a second action for manual debugging and demonstrations.

    ``maneuver`` is a separately named task variant in which the controller
    also chooses the speed, forward or reverse, as a second normalized action
    scaled by the forward or reverse speed limit.  The plant still limits
    acceleration, so the vehicle speeds up, slows down, and stops to change
    direction as a real one does.  Its observation adds the driving direction
    of the route at the vehicle and the distance to the next change of
    direction.  It is not the fixed-speed interface of the primary
    PPO-versus-NMPC comparison.

    With ``clearance_rays`` set in the task settings the observation also
    ends with that many range readings from the tractor and from the trailer
    to the nearest wall or obstacle (see
    :class:`trailer_docking.safety.clearance.RangeSensor`).

    ``backend`` selects the plant: ``"2d"`` is the canonical kinematic
    simulator and the research default; ``"3d"`` drives the generated MuJoCo
    model through the same command and state contract.  Observation, reward,
    and every terminal event are computed from the shared planar state in both
    cases.  Event-level agreement between the two backends has not been
    validated, so 3D episodes are not interchangeable with 2D results.

    ``planner`` names the registered route planner
    (:mod:`trailer_docking.paths.planners`) that produces each episode's
    reference path.  The reward's lateral and heading terms penalize deviation
    from that path, so the planner defines what "staying on the route" means.

    ``obstacles`` are static boxes in the dock frame.  Touching one ends the
    episode as a collision in both backends, and the MuJoCo scene contains
    them as bodies.  The observation does not describe them: a controller
    avoids them only by following a route planned around them.
    """

    metadata: dict[str, Any] = {  # noqa: RUF012
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10,
    }

    def __init__(
        self,
        *,
        vehicle: VehicleConfiguration | None = None,
        dock: DockConfiguration | None = None,
        vehicle_path: str | Path = DEFAULT_VEHICLE_PATH,
        dock_path: str | Path = DEFAULT_DOCK_PATH,
        task_path: str | Path = DEFAULT_TASK_PATH,
        trailer_variant: str | None = None,
        action_mode: ActionMode = "fixed_reverse",
        backend: Backend = "2d",
        planner: str = DEFAULT_PLANNER,
        obstacles: Sequence[Obstacle] = (),
        render_mode: Literal["human", "rgb_array"] | None = None,
        task_settings: DockingTaskConfiguration | None = None,
        reference_path: ReferencePath | None = None,
        scale_goal_by_workspace: bool = False,
    ) -> None:
        super().__init__()
        if action_mode not in ACTION_MODES:
            raise ValueError(
                "action_mode must be 'fixed_reverse', 'teleop', or 'maneuver'"
            )
        if backend not in BACKENDS:
            raise ValueError("backend must be '2d' or '3d'")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"unsupported render_mode={render_mode!r}")
        self.vehicle = vehicle or load_vehicle_configuration(vehicle_path)
        if trailer_variant is not None:
            self.vehicle = self.vehicle.with_trailer_variant(trailer_variant)
        self.dock = dock or load_dock_configuration(dock_path)
        self.action_mode = action_mode
        self.backend: Backend = backend
        self.planner = validate_planner(planner)
        self.obstacles: tuple[Obstacle, ...] = tuple(obstacles)
        self.render_mode = render_mode
        self.settings = task_settings or load_docking_task_configuration(task_path)
        if reference_path is not None and not isinstance(reference_path, ReferencePath):
            raise TypeError("reference_path must be ReferencePath or None")
        self.reference_path = reference_path
        self._scale_goal_by_workspace = scale_goal_by_workspace
        action_size = 1 if action_mode == "fixed_reverse" else 2
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(action_size,), dtype=np.float32
        )
        observation_size = (
            15
            + 2 * len(self.settings.preview_distances)
            + (2 if action_mode == "maneuver" else 0)
            + 2 * self.settings.clearance_rays
        )
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(observation_size,),
            dtype=np.float32,
        )
        self.simulator: SimulatorBackend = self._make_simulator()
        self.path: ReferencePath
        self.observation_builder: ObservationBuilder
        self.tracking: TrackingState
        self.status: TaskStatus
        self._x_bounds: Bounds1D
        self._y_bounds: Bounds1D
        self._previous_distance = 0.0
        self._previous_lateral_distance = 0.0
        self._previous_heading_distance = 0.0
        self._previous_speed_command = 0.0
        self._speed_command = 0.0
        self._range_sensor: RangeSensor | None = None
        self._ranges: tuple[float, ...] = ()
        self._obstacle_polygons: tuple[tuple[Point2D, ...], ...] = ()
        self._obstacle_clearance = float("inf")
        self._progress_ceiling = float("inf")
        self._previous_near_dock_score = 0.0
        self._previous_dock_proximity = 0.0
        self._previous_rig_alignment = 0.0
        self._steps = 0
        self._episode_ended = False
        self._last_reward = 0.0
        self._reward_terms: dict[str, float] = {}
        self._renderer: DockingRenderer | None = None
        self._controller_label: str | None = None
        self._measurement_noise: tuple[float, float, float] | None = None
        self._measurement_rng = np.random.default_rng(0)
        self._measurement_filter_gain = 0.0
        self._estimate: PlanarKinematicState | None = None
        self._measurement_model = KinematicSimulator(self.vehicle)
        self.measured_state: VehicleState
        self.measured_tracking: TrackingState
        self._measured_errors: DockingErrors
        self.reset()

    def _set_obstacles(self, obstacles: object) -> None:
        """Replace the static obstacles for the episode about to start."""

        boxes: tuple[Obstacle, ...] = tuple(cast(Any, obstacles))
        if not all(isinstance(box, Obstacle) for box in boxes):
            raise ValueError("options['obstacles'] must be Obstacle objects")
        if boxes == self.obstacles:
            return
        self.obstacles = boxes
        if self.backend == "3d":
            # The MuJoCo scene contains the obstacles as bodies.
            self.simulator = self._make_simulator()

    def _make_simulator(self) -> SimulatorBackend:
        if self.backend == "2d":
            return KinematicSimulator(self.vehicle)
        # Imported here so the 2D task needs no MuJoCo installation.
        from trailer_docking.simulators.mujoco.adapter import MujocoSimulator

        return MujocoSimulator(self.vehicle, self.dock, obstacles=self.obstacles)

    @property
    def state(self) -> VehicleState:
        return self.simulator.state

    @property
    def episode_steps(self) -> int:
        return self._steps

    @property
    def controller_label(self) -> str | None:
        """Human-readable control method shown by the renderer."""

        return self._controller_label

    def set_controller_label(self, label: str | None) -> None:
        """Set display-only controller metadata without changing task state."""

        if label is not None and not isinstance(label, str):
            raise TypeError("controller label must be a string or None")
        cleaned = None if label is None else label.strip()
        self._controller_label = cleaned or None
        if self._renderer is not None:
            self._renderer.set_controller_label(self._controller_label)

    def _start_from_options(
        self, options: Mapping[str, Any]
    ) -> tuple[Pose2D, float, float]:
        pose = options.get("tractor_pose")
        trailer_yaw = options.get("trailer_yaw")
        steering_angle = options.get("steering_angle", 0.0)
        if pose is not None:
            if not isinstance(pose, Pose2D):
                raise ValueError("options['tractor_pose'] must be Pose2D")
            yaw = pose.yaw if trailer_yaw is None else trailer_yaw
            return pose, float(yaw), float(steering_angle)

        pose = default_start_pose(self.vehicle, self.dock.geometry, self.settings)
        yaw = pose.yaw
        if bool(options.get("randomize", False)):
            lateral = float(self.np_random.uniform(-1.0, 1.0))
            heading = float(self.np_random.uniform(-0.12, 0.12))
            articulation = float(self.np_random.uniform(-0.08, 0.08))
            pose = Pose2D(pose.x, lateral, heading)
            yaw = heading - articulation
        return pose, float(yaw), float(steering_angle)

    def _build_path(self, state: VehicleState) -> ReferencePath:
        return plan_reference(
            self.planner,
            self.vehicle.geometry,
            self.dock.geometry,
            state,
            self.obstacles,
            **route_options(
                self.vehicle, self.dock.geometry, self.settings, state.tractor_pose
            ),
        )

    def _next_cusp(self) -> float:
        """Arc length of the next change of direction ahead, or 0 if none."""

        return max(
            (
                cusp
                for cusp in self.path.cusp_progresses
                if cusp < self._progress_ceiling
            ),
            default=0.0,
        )

    def set_measurement_noise(
        self,
        noise: tuple[float, float, float] | None,
        rng: np.random.Generator,
        filter_gain: float = 0.0,
    ) -> None:
        """Set the measurement noise applied from the next reset on.

        ``noise`` is ``(position, heading, articulation)`` standard deviations
        in metres and radians; ``None`` gives every method the true state.
        ``filter_gain`` strictly between 0 and 1 smooths the measurement with
        a fixed-gain observer built on the kinematic model.
        """

        self._measurement_noise = noise
        self._measurement_rng = rng
        self._measurement_filter_gain = filter_gain

    def _filtered(
        self, state: VehicleState, pose: Pose2D, trailer_yaw: float, restart: bool
    ) -> tuple[Pose2D, float]:
        """Advance the previous estimate with the model, then correct it."""

        gain = self._measurement_filter_gain
        previous = self._estimate
        if restart or previous is None or not 0.0 < gain < 1.0:
            x, y, yaw, trailer = pose.x, pose.y, pose.yaw, wrap_angle(trailer_yaw)
        else:
            timing = self.vehicle.timing
            steps = timing.kinematic_substeps_per_control
            dt = timing.kinematic_integration_step
            # Speed and steering angle are measured exactly; their change
            # over the period is the input that moved the vehicle.
            control = KinematicInput(
                steering_rate=(state.steering_angle - previous.steering_angle)
                / (steps * dt),
                longitudinal_acceleration=(
                    state.longitudinal_speed - previous.longitudinal_speed
                )
                / (steps * dt),
            )
            predicted = previous
            for _ in range(steps):
                predicted = self._measurement_model.model.rk4_step(
                    predicted, control, dt
                )
            x = predicted.tractor_x + gain * (pose.x - predicted.tractor_x)
            y = predicted.tractor_y + gain * (pose.y - predicted.tractor_y)
            yaw = wrap_angle(
                predicted.tractor_yaw
                + gain * wrap_angle(pose.yaw - predicted.tractor_yaw)
            )
            trailer = wrap_angle(
                predicted.trailer_yaw
                + gain * wrap_angle(trailer_yaw - predicted.trailer_yaw)
            )
        self._estimate = PlanarKinematicState(
            tractor_x=x,
            tractor_y=y,
            tractor_yaw=yaw,
            trailer_yaw=trailer,
            steering_angle=state.steering_angle,
            longitudinal_speed=state.longitudinal_speed,
            simulation_time=0.0,
        )
        return Pose2D(x, y, yaw), trailer

    def _measure(
        self, state: VehicleState, near_progress: float, *, restart: bool = False
    ) -> None:
        """Set what the controller is shown: the state, with noise if any.

        The noisy tractor pose and articulation angle are turned back into
        a rigid vehicle state, from which the route position and docking
        errors are recomputed.  Speeds, rates, and the steering angle are
        passed through unchanged.
        """

        if self._measurement_noise is None:
            self.measured_state = state
            self.measured_tracking = self.tracking
            self._measured_errors = self.status.errors
            return
        position, heading, articulation = self._measurement_noise
        dx, dy, dyaw, dgamma = self._measurement_rng.normal(
            0.0, (position, position, heading, articulation)
        )
        pose = Pose2D(
            state.tractor_pose.x + float(dx),
            state.tractor_pose.y + float(dy),
            state.tractor_pose.yaw + float(dyaw),
        )
        pose, trailer_yaw = self._filtered(
            state,
            pose,
            pose.yaw - (state.articulation_angle + float(dgamma)),
            restart,
        )
        steering_limit = self.vehicle.limits.steering_angle_abs_max
        rebuilt = self._measurement_model.reset(
            pose,
            trailer_yaw,
            # Only the rigid geometry is taken from this; a simulated
            # steering joint can read slightly past the limit it accepts.
            steering_angle=min(
                max(state.steering_angle, -steering_limit), steering_limit
            ),
        )
        self.measured_state = replace(
            rebuilt,
            steering_angle=state.steering_angle,
            steering_rate=state.steering_rate,
            longitudinal_speed=state.longitudinal_speed,
            tractor_yaw_rate=state.tractor_yaw_rate,
            trailer_yaw_rate=state.trailer_yaw_rate,
            simulation_time=state.simulation_time,
        )
        # Which leg of the route is being driven is decided by the true
        # state; the measurement only places the vehicle on that leg.
        self.measured_tracking = self._tracking(
            self.measured_state, near_progress, commit=False
        )
        self._measured_errors = docking_errors(
            self.measured_state, self.vehicle, self.dock.geometry
        )
        if self._range_sensor is not None:
            self._ranges = self._range_sensor.read(self.measured_state)

    def _tracking(
        self,
        state: VehicleState,
        near_progress: float | None = None,
        *,
        commit: bool = True,
    ) -> TrackingState:
        docking = self.vehicle.trailer.rear_face(state.trailer_pose)
        if near_progress is None or not self.path.directions:
            return tracking_state(
                state, self.path, docking, self.settings.preview_distances
            )
        # A route with direction changes runs close to itself, so the vehicle
        # is located near where it was, and only on the leg it is driving:
        # between the cusp it last reached and the next one.  The legs on
        # both sides of a cusp leave it side by side, so without these limits
        # the projection can fall onto a neighbouring leg and the route's
        # driving direction would flip back and forth.
        window = TRACKING_WINDOW_FRACTION * self.vehicle.trailer.hitch_to_axle

        def locate(near: float) -> TrackingState:
            return tracking_state(
                state,
                self.path,
                docking,
                self.settings.preview_distances,
                near_progress=near,
                window=window,
                max_progress=min(self._progress_ceiling, self.path.length),
                min_progress=self._next_cusp(),
            )

        tracking = locate(near_progress)
        # Reaching a change of direction commits the vehicle to the next leg.
        next_cusp = self._next_cusp()
        if (
            commit
            and next_cusp > 0.0
            and tracking.progress <= next_cusp + CUSP_TOLERANCE
        ):
            self._progress_ceiling = next_cusp
            tracking = locate(min(tracking.progress, next_cusp))
        return tracking

    def _sense(self, state: VehicleState) -> None:
        """Update the range readings and the obstacle clearance."""

        if self._range_sensor is not None:
            self._ranges = self._range_sensor.read(state)
        if self._obstacle_polygons and (
            self.settings.reward_clearance > 0.0 or self._range_sensor is not None
        ):
            self._obstacle_clearance = body_clearance(
                state, self.vehicle.geometry, self._obstacle_polygons
            )
        else:
            self._obstacle_clearance = float("inf")

    def _observation(
        self, state: VehicleState, tracking: TrackingState, errors: DockingErrors
    ) -> FloatArray:
        return self.observation_builder.build(
            state,
            tracking,
            errors.longitudinal,
            errors.lateral,
            errors.trailer_yaw,
            self._ranges,
        )

    def _info(self) -> dict[str, Any]:
        return {
            "vehicle_specification": self.vehicle.specification_id,
            "vehicle_fingerprint": self.vehicle.effective_fingerprint,
            "dock_specification": self.dock.geometry.specification_id,
            "dock_fingerprint": self.dock.source_fingerprint,
            "task_specification": self.settings.specification_id,
            "task_fingerprint": self.settings.source_fingerprint,
            "simulator_backend": self.backend,
            "planner": self.planner,
            "is_success": self.status.success,
            "termination_reason": self.status.reason,
            "collision": self.status.collision.collided,
            "collision_contacts": self.status.collision.contacts,
            "jackknifed": self.status.articulation.jackknifed,
            "soft_articulation_limit": self.status.articulation.soft_limit_reached,
            "out_of_bounds": self.status.out_of_bounds,
            "trailer_completely_inside": self.status.trailer_completely_inside,
            "docking_error_longitudinal": self.status.errors.longitudinal,
            "docking_error_lateral": self.status.errors.lateral,
            "docking_error_yaw": self.status.errors.trailer_yaw,
            "route_direction": self.tracking.direction,
            "route_has_directions": bool(self.path.directions),
            "obstacle_clearance": (
                None
                if self._obstacle_clearance == float("inf")
                else self._obstacle_clearance
            ),
            "tractor_dock_heading_error_rad": self._tractor_dock_heading(self.state),
            "full_rig_success": self._full_rig_success(self.state),
            "path_progress": self.tracking.progress,
            "path_lateral_error_m": self.tracking.lateral_error,
            "path_tractor_heading_error_rad": self.tracking.tractor_heading_error,
            "path_trailer_heading_error_rad": self.tracking.trailer_heading_error,
            "distance_to_goal": self.tracking.distance_to_goal,
            "reference_path_length": self.path.length,
            "reward_terms": dict(self._reward_terms),
            "applied_command": self.simulator.applied_command.to_dict(),
            "episode_steps": self._steps,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Reset deterministically; optional randomized starts use Gym's RNG."""

        super().reset(seed=seed)
        reset_options = options or {}
        pose, trailer_yaw, steering = self._start_from_options(reset_options)
        if "obstacles" in reset_options:
            self._set_obstacles(reset_options["obstacles"])
        state = self.simulator.reset(pose, trailer_yaw, steering_angle=steering)
        selected_path = reset_options.get("reference_path", self.reference_path)
        if selected_path is not None and not isinstance(selected_path, ReferencePath):
            raise ValueError("options['reference_path'] must be ReferencePath")
        self.path = selected_path or self._build_path(state)
        self._x_bounds, self._y_bounds = self._workspace_bounds(pose)
        self._obstacle_polygons = tuple(
            tuple(obstacle.polygon()) for obstacle in self.obstacles
        )
        self._range_sensor = (
            RangeSensor(
                self.vehicle.geometry,
                (
                    *dock_wall_polygons(self.dock.geometry).values(),
                    *self._obstacle_polygons,
                ),
                rays_per_body=self.settings.clearance_rays,
                max_range=self.settings.clearance_range,
            )
            if self.settings.clearance_rays > 0
            else None
        )
        self._ranges = ()
        goal_position_scale = None
        if self._scale_goal_by_workspace:
            goal_position_scale = (
                max(abs(self._x_bounds.minimum), abs(self._x_bounds.maximum), 1.0),
                max(abs(self._y_bounds.minimum), abs(self._y_bounds.maximum), 1.0),
            )
        self.observation_builder = ObservationBuilder(
            self.vehicle,
            self.dock.geometry,
            self.path,
            self.settings.preview_distances,
            goal_position_scale=goal_position_scale,
            route_features=self.action_mode == "maneuver",
            range_names=()
            if self._range_sensor is None
            else self._range_sensor.names(),
            range_scale=self.settings.clearance_range,
            lateral_scale=self.settings.observation_lateral_scale,
            distance_scale=self.settings.observation_distance_scale,
        )
        # The vehicle starts at the far end of its route.
        self._progress_ceiling = float("inf")
        self.tracking = self._tracking(state, self.path.length)
        self._best_distance = self.tracking.distance_to_goal
        self._stalled_steps = 0
        self._stall_cut_off = False
        self._sense(state)
        self.status = evaluate_task(
            state,
            self.vehicle,
            self.dock.geometry,
            self._x_bounds,
            self._y_bounds,
            self.obstacles,
        )
        self._previous_distance = self.tracking.distance_to_goal
        lateral_scale = max(self.dock.geometry.interior_width, 1.0)
        self._previous_lateral_distance = (
            abs(self.tracking.lateral_error) / lateral_scale
        )
        self._previous_heading_distance = abs(self.tracking.trailer_heading_error)
        self._previous_speed_command = 0.0
        self._speed_command = 0.0
        self._previous_near_dock_score = self._near_dock_score(state)
        self._previous_dock_proximity = self._dock_proximity()
        self._previous_rig_alignment = self._rig_alignment_score(state)
        self._steps = 0
        self._episode_ended = False
        self._last_reward = 0.0
        self._reward_terms = {}
        if self._renderer is not None:
            self._renderer.reset_path(self.path)
        self._measure(state, self.path.length, restart=True)
        observation = self._observation(
            self.measured_state, self.measured_tracking, self._measured_errors
        )
        if self.render_mode == "human":
            self.render()
        return observation, self._info()

    def _workspace_bounds(self, pose: Pose2D) -> tuple[Bounds1D, Bounds1D]:
        return workspace_bounds(pose, self.dock.geometry, self.settings, self.vehicle)

    def _command(self, action: ActionArray) -> VehicleCommand:
        rate = float(action[0]) * self.vehicle.limits.steering_rate_abs_max
        if self.action_mode == "fixed_reverse":
            speed = self.vehicle.command.nominal_target_speed
        else:
            normalized_speed = float(action[1])
            self._speed_command = normalized_speed
            speed_limit = (
                self.vehicle.limits.forward_speed_max
                if normalized_speed >= 0.0
                else self.vehicle.limits.reverse_speed_abs_max
            )
            speed = normalized_speed * speed_limit
        return VehicleCommand(rate, speed)

    def _near_dock_score(self, state: VehicleState) -> float:
        if not self.settings.reward_near_dock or self.status.terminated:
            return 0.0
        errors = self.status.errors
        distance = hypot(errors.longitudinal, errors.lateral)
        position_score = max(0.0, 1.0 - distance / 1.0)
        heading_score = max(0.0, 1.0 - abs(errors.trailer_yaw) / radians(15.0))
        articulation_score = max(
            0.0, 1.0 - abs(state.articulation_angle) / radians(20.0)
        )
        return position_score * heading_score * articulation_score

    def _terminal_rewards(self) -> dict[str, float]:
        return {
            "success": self.settings.reward_success if self.status.success else 0.0,
            "collision": -self.settings.reward_collision
            if self.status.collision.collided
            else 0.0,
            "jackknife": -self.settings.reward_jackknife
            if self.status.articulation.jackknifed
            else 0.0,
            "out_of_bounds": -self.settings.reward_out_of_bounds
            if self.status.out_of_bounds
            else 0.0,
        }

    def _dock_proximity(self) -> float:
        if not self.settings.reward_dock_proximity:
            return 0.0
        errors = self.status.errors
        distance = hypot(errors.longitudinal, errors.lateral)
        return self.settings.reward_dock_proximity * max(
            0.0, 1.0 - distance / self.settings.dock_proximity_radius_m
        )

    def _tractor_dock_heading(self, state: VehicleState) -> float:
        return wrap_angle(
            state.tractor_pose.yaw - self.dock.geometry.target_trailer_yaw
        )

    def _rig_alignment_score(self, state: VehicleState) -> float:
        finish = self.settings.full_rig_finish
        if finish is None:
            return 0.0
        errors = self.status.errors
        distance = hypot(errors.longitudinal, errors.lateral)
        radius = self.settings.dock_proximity_radius_m
        if distance >= radius:
            return 0.0
        scale = radians(finish.shaping_angle_scale_deg)
        yaw = self._tractor_dock_heading(state)
        alignment = exp(
            -0.5 * ((yaw / scale) ** 2 + (state.articulation_angle / scale) ** 2)
        )
        return finish.shaping_reward * (1.0 - distance / radius) * alignment

    def _full_rig_success(self, state: VehicleState) -> bool | None:
        finish = self.settings.full_rig_finish
        if finish is None:
            return None
        if (
            not self.status.success
            or abs(self._tractor_dock_heading(state))
            > radians(finish.tractor_heading_tolerance_deg)
            or abs(state.articulation_angle)
            > radians(finish.articulation_tolerance_deg)
        ):
            return False
        dock = self.dock.geometry
        half_width = dock.interior_width / 2.0 - dock.collision_margin
        footprint = self.vehicle.tractor.footprint(state.tractor_pose) + (
            self.vehicle.trailer.footprint(state.trailer_pose)
        )
        return all(
            dock.collision_margin <= point.x <= finish.envelope_depth_m
            and abs(point.y) <= half_width
            for point in footprint
        )

    def _finish_reward(self, terms: dict[str, float], state: VehicleState) -> float:
        unsuccessful_end = not self.status.success and (
            self.status.terminated
            or self._stall_cut_off
            or self._steps >= self.settings.max_episode_steps
        )
        if self.settings.reward_dock_proximity:
            proximity = 0.0 if unsuccessful_end else self._dock_proximity()
            terms["dock_proximity"] = proximity - self._previous_dock_proximity
            self._previous_dock_proximity = proximity
        finish = self.settings.full_rig_finish
        if finish is not None:
            alignment = 0.0 if unsuccessful_end else self._rig_alignment_score(state)
            terms["rig_alignment"] = alignment - self._previous_rig_alignment
            terms["full_rig_bonus"] = (
                finish.completion_bonus if self._full_rig_success(state) else 0.0
            )
            self._previous_rig_alignment = alignment
        self._reward_terms = terms
        return float(sum(terms.values()))

    def _reward(self, state: VehicleState) -> float:
        progress = self._previous_distance - self.tracking.distance_to_goal
        progress_reward = self.settings.reward_progress * progress
        weights = self.settings.gaussian_tracking_weights
        if weights:
            score = gaussian_tracking_reward(
                weights,
                self.tracking.tractor_heading_error,
                self.tracking.trailer_heading_error,
                self.tracking.lateral_error,
            )
            alignment_penalty = self.settings.gaussian_alignment_penalty
            if alignment_penalty is None:
                terms = {"tracking_gaussian": score, "progress": progress_reward}
            else:
                terms = {
                    "progress": min(progress_reward, 0.0)
                    + max(progress_reward, 0.0) * score,
                    "misalignment": -alignment_penalty * (1.0 - score),
                }
            return self._finish_reward({**terms, **self._terminal_rewards()}, state)
        tracking_scale = self.settings.progress_tracking_scale
        tracking_discount = (
            1.0
            if tracking_scale is None
            else 1.0 + (self.tracking.lateral_error / tracking_scale) ** 2
        )
        lateral_scale = max(self.dock.geometry.interior_width, 1.0)
        heading = self.tracking.trailer_heading_error
        lateral_distance = abs(self.tracking.lateral_error) / lateral_scale
        lateral_improvement = self._previous_lateral_distance - lateral_distance
        if self.settings.balanced_tracking:
            nominal_travel = (
                abs(self.vehicle.command.nominal_target_speed)
                * self.vehicle.timing.controller_period
            )
            progress_reward = min(
                progress_reward, self.settings.reward_progress * nominal_travel
            )
            lateral_improvement = max(
                -1.0, min(1.0, lateral_improvement * lateral_scale / nominal_travel)
            )
        if progress_reward > 0.0:
            progress_reward /= tracking_discount
            if self.settings.progress_heading_gate_deg:
                full, zero = self.settings.progress_heading_gate_deg
                angle = degrees(abs(heading))
                progress_reward *= max(0.0, min(1.0, (zero - angle) / (zero - full)))
        lateral_change_multiplier = (
            1.0
            if lateral_improvement >= 0.0
            else self.settings.reward_lateral_deviation_multiplier
        )
        heading_distance = abs(heading)
        heading_improvement = self._previous_heading_distance - heading_distance
        articulation = (
            state.articulation_angle / self.vehicle.limits.articulation_hard_abs_max
        )
        steering_rate = state.steering_rate / self.vehicle.limits.steering_rate_abs_max
        limits = self.vehicle.limits
        # Beyond the soft articulation limit the penalty grows toward the
        # jackknife threshold, so the gradient points away from it long
        # before the terminal penalty applies.
        soft_excess = max(
            abs(state.articulation_angle) - limits.articulation_soft_abs_max, 0.0
        ) / (limits.articulation_hard_abs_max - limits.articulation_soft_abs_max)
        # A body closer to an obstacle than the safe distance is penalized
        # in proportion to how far inside that distance it is.
        intrusion = max(
            1.0 - self._obstacle_clearance / self.settings.clearance_safe_distance,
            0.0,
        )
        speed = state.longitudinal_speed
        against_route = (
            abs(speed) / max(limits.forward_speed_max, limits.reverse_speed_abs_max)
            if abs(speed) > SPEED_DEADBAND and speed * self.tracking.direction < 0.0
            else 0.0
        )
        speed_change = self._speed_command - self._previous_speed_command
        # Speed above an envelope that falls linearly from the speed limit of
        # the direction of travel to a floor at the docking point is
        # penalized, so that a fast final approach is not free.
        speed_limit = (
            limits.reverse_speed_abs_max if speed < 0.0 else limits.forward_speed_max
        )
        dock_errors = self.status.errors
        envelope = self.settings.approach_speed_floor + max(
            speed_limit - self.settings.approach_speed_floor, 0.0
        ) * min(
            hypot(dock_errors.longitudinal, dock_errors.lateral)
            / self.settings.approach_speed_distance,
            1.0,
        )
        approach_excess = max(abs(speed) - envelope, 0.0)
        lateral_penalized = self.tracking.lateral_error / lateral_scale
        if self.settings.lateral_error_saturation > 0.0:
            # A bounded penalty keeps a large excursion from outweighing
            # every other term, which otherwise teaches standing still.
            lateral_penalized = min(
                abs(lateral_penalized), self.settings.lateral_error_saturation
            )
        self._previous_speed_command = self._speed_command
        terms = {
            "progress": progress_reward,
            "time": -self.settings.reward_time,
            # A task with a saturation bound keeps its bounded quadratic
            # penalty; every other task uses the shared lateral cost.
            "lateral": -self.settings.reward_lateral_error * lateral_penalized**2
            if self.settings.lateral_error_saturation > 0.0
            else -lateral_deviation_cost(
                self.settings,
                self.tracking.lateral_error,
                self.dock.geometry.interior_width,
            ),
            "heading": -self.settings.reward_heading_error * heading**2,
            "lateral_improvement": self.settings.reward_lateral_improvement
            * lateral_change_multiplier
            * lateral_improvement,
            "heading_improvement": self.settings.reward_heading_improvement
            * heading_improvement,
            "articulation": -self.settings.reward_articulation * articulation**2,
            "steering_rate": -self.settings.reward_steering_rate * steering_rate**2,
            **self._terminal_rewards(),
        }
        # Optional terms appear only when their weight is set, so the reward
        # breakdown of every existing task is unchanged.
        optional = {
            "articulation_soft": -self.settings.reward_articulation_soft
            * soft_excess**2,
            "clearance": -self.settings.reward_clearance * intrusion**2,
            "wrong_direction": -self.settings.reward_wrong_direction * against_route,
            "speed_change": -self.settings.reward_speed_change * speed_change**2,
            "approach_speed": -self.settings.reward_approach_speed * approach_excess**2,
        }
        optional_weights = {
            "articulation_soft": self.settings.reward_articulation_soft,
            "clearance": self.settings.reward_clearance,
            "wrong_direction": self.settings.reward_wrong_direction,
            "speed_change": self.settings.reward_speed_change,
            "approach_speed": self.settings.reward_approach_speed,
        }
        terms.update(
            {name: optional[name] for name in optional if optional_weights[name] > 0.0}
        )
        if self.settings.reward_dock_position_error:
            errors = self.status.errors
            terms["dock_position"] = -dock_position_cost(
                self.settings, hypot(errors.longitudinal, errors.lateral)
            )
        if self.settings.reward_near_dock:
            near_dock_score = self._near_dock_score(state)
            terms["near_dock"] = self.settings.reward_near_dock * (
                near_dock_score - self._previous_near_dock_score
            )
            self._previous_near_dock_score = near_dock_score
        return self._finish_reward(terms, state)

    def step(
        self, action: ActionArray
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Advance one controller period and evaluate all task conditions."""

        command = self._command(self._validate_action(action))
        return self._finish_step(self.simulator.step(command), command)

    def _validate_action(self, action: ActionArray) -> ActionArray:
        if self._episode_ended:
            raise RuntimeError("step() called after episode end; call reset()")
        candidate = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(candidate):
            raise ValueError(
                f"action must be finite, shape {self.action_space.shape}, in [-1, 1]"
            )
        return candidate

    def _finish_step(
        self, state: VehicleState, requested_command: VehicleCommand
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        self._steps += 1
        self.tracking = self._tracking(state, self.tracking.progress)
        self._sense(state)
        self.status = evaluate_task(
            state,
            self.vehicle,
            self.dock.geometry,
            self._x_bounds,
            self._y_bounds,
            self.obstacles,
        )
        # A vehicle that stops making progress along its route cannot finish;
        # ending the episode early keeps training samples on useful driving.
        if self.tracking.distance_to_goal < self._best_distance - STALL_PROGRESS:
            self._best_distance = self.tracking.distance_to_goal
            self._stalled_steps = 0
        else:
            self._stalled_steps += 1
        stalled = 0 < self.settings.stall_steps <= self._stalled_steps
        # Decided before the reward so that end-of-episode terms see it.
        self._stall_cut_off = stalled and not self.status.terminated
        reward = self._reward(state)
        self._last_reward = reward
        self._previous_distance = self.tracking.distance_to_goal
        self._previous_lateral_distance = abs(self.tracking.lateral_error) / max(
            self.dock.geometry.interior_width, 1.0
        )
        self._previous_heading_distance = abs(self.tracking.trailer_heading_error)
        terminated = self.status.terminated
        truncated = not terminated and (
            stalled or self._steps >= self.settings.max_episode_steps
        )
        if stalled and truncated and self.settings.reward_stall > 0.0:
            reward -= self.settings.reward_stall
            self._reward_terms["stall"] = -self.settings.reward_stall
            self._last_reward = reward
        self._episode_ended = terminated or truncated
        self._measure(state, self.measured_tracking.progress)
        observation = self._observation(
            self.measured_state, self.measured_tracking, self._measured_errors
        )
        info = self._info()
        info["requested_command"] = requested_command.to_dict()
        if truncated:
            info["termination_reason"] = "time_limit"
            info["stalled"] = stalled
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        """Render through the backend-independent Matplotlib top-down view."""

        if self.render_mode is None:
            return None
        if self._renderer is None:
            self._renderer = self._make_renderer()
        return self._renderer.render(
            self.state,
            self.tracking,
            self.status,
            self._last_reward,
        )

    def _make_renderer(self) -> DockingRenderer:
        return DockingRenderer(
            self.vehicle,
            self.dock,
            self.path,
            cast(Literal["human", "rgb_array"], self.render_mode),
            self._x_bounds,
            self._y_bounds,
            self._controller_label,
        )

    @property
    def figure(self) -> Any:
        """Matplotlib figure used by the interactive teleoperation entry point."""

        if self._renderer is None:
            self.render()
        return None if self._renderer is None else self._renderer.view.figure

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
