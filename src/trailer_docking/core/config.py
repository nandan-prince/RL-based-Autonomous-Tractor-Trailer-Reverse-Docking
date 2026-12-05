"""Strict loaders and typed configuration for frozen project specifications."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isclose, isfinite, pi, tan
from pathlib import Path
from typing import Any

import yaml

from trailer_docking.core.geometry import (
    Bounds1D,
    DockGeometry,
    TractorGeometry,
    TrailerGeometry,
    VehicleGeometry,
    WheelGeometry,
)
from trailer_docking.core.state import Point2D, wrap_angle

CURRENT_SCHEMA_VERSION = 1
# Upper bound on integration substeps per controller period.  It rejects
# denormal or mistyped step sizes that would never finish one step.
MAX_SUBSTEPS_PER_CONTROL = 100_000


class ConfigurationError(ValueError):
    """Raised when a configuration violates the shared specification schema."""


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{path} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ConfigurationError(f"{path} keys must be strings")
    return value


def _exact_keys(data: Mapping[str, Any], expected: set[str], path: str) -> None:
    actual = set(data)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ConfigurationError(
            f"{path} has invalid fields; missing={missing}, unknown={unknown}"
        )


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{path} must be a non-empty string")
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{path} must be a real number")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ConfigurationError(f"{path} must be finite") from error
    if not isfinite(converted):
        raise ConfigurationError(f"{path} must be finite")
    return converted


def _integer(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{path} must be an integer")
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{path} must be a boolean")
    return value


def _number_sequence(value: Any, length: int, path: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigurationError(f"{path} must be a sequence")
    if len(value) != length:
        raise ConfigurationError(f"{path} must contain exactly {length} values")
    return tuple(_number(item, f"{path}[{index}]") for index, item in enumerate(value))


def _numbers(value: Any, path: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigurationError(f"{path} must be a sequence")
    return tuple(_number(item, f"{path}[{index}]") for index, item in enumerate(value))


def _string_sequence(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigurationError(f"{path} must be a sequence")
    result = tuple(_text(item, f"{path}[{index}]") for index, item in enumerate(value))
    if len(result) != len(set(result)):
        raise ConfigurationError(f"{path} cannot contain duplicate names")
    return result


def _bounds(value: Any, path: str) -> Bounds1D:
    minimum, maximum = _number_sequence(value, 2, path)
    try:
        return Bounds1D(minimum, maximum)
    except ValueError as error:
        raise ConfigurationError(f"{path}: {error}") from error


def _normalized_fingerprint(data: Mapping[str, Any]) -> str:
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()


class _StrictLoader(yaml.SafeLoader):  # type: ignore[misc]
    """Safe YAML loader that rejects duplicate mapping keys.

    Plain ``safe_load`` silently keeps the last duplicate, which would let a
    frozen value be overridden further down a file without any error.
    """


def _construct_unique_mapping(
    loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            # ``<<: *anchor`` is resolved by the base constructor below; keys
            # it brings in may legitimately be overridden by explicit ones.
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
        except TypeError:
            # Unhashable keys are rejected by the base constructor below.
            continue
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return dict(loader.construct_mapping(node, deep=deep))


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _read_yaml(path: str | Path) -> tuple[Mapping[str, Any], Path]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ConfigurationError(f"configuration file does not exist: {resolved}")
    try:
        # The loader class is a SafeLoader subclass that also rejects
        # duplicate mapping keys.
        loaded = yaml.load(resolved.read_text(encoding="utf-8"), Loader=_StrictLoader)
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigurationError(f"cannot read {resolved}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigurationError(f"invalid YAML in {resolved}: {error}") from error
    return _mapping(loaded, str(resolved)), resolved


@dataclass(frozen=True, slots=True)
class UnitSystem:
    """Units admitted by schema version 1."""

    length: str
    angle: str
    time: str | None = None
    mass: str | None = None

    def __post_init__(self) -> None:
        if self.length != "m" or self.angle != "rad":
            raise ConfigurationError("schema version 1 requires metres and radians")
        if self.time is not None and self.time != "s":
            raise ConfigurationError("schema version 1 requires seconds")
        if self.mass is not None and self.mass != "kg":
            raise ConfigurationError("schema version 1 requires kilograms")


@dataclass(frozen=True, slots=True)
class CoordinateConventions:
    """Fixed cross-simulator axes and sign conventions."""

    body_forward_axis: str
    body_left_axis: str
    world_up_axis: str
    positive_yaw: str
    positive_steering: str
    positive_speed: str
    articulation: str

    def __post_init__(self) -> None:
        expected = {
            "body_forward_axis": "+x",
            "body_left_axis": "+y",
            "world_up_axis": "+z",
            "positive_yaw": "counterclockwise",
            "positive_steering": "left",
            "positive_speed": "forward",
            "articulation": "wrap(tractor_yaw - trailer_yaw)",
        }
        for name, expected_value in expected.items():
            if getattr(self, name) != expected_value:
                raise ConfigurationError(
                    f"schema version 1 requires {name}={expected_value!r}"
                )


@dataclass(frozen=True, slots=True)
class VehicleLimits:
    """Shared plant and safety limits."""

    steering_angle_abs_max: float
    steering_rate_abs_max: float
    forward_speed_max: float
    reverse_speed_abs_max: float
    longitudinal_acceleration_abs_max: float
    articulation_soft_abs_max: float
    articulation_hard_abs_max: float
    mujoco_hitch_mechanical_abs_max: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isfinite(value) or value <= 0.0:
                raise ConfigurationError(f"limits.{name} must be finite and positive")
        if not (
            self.articulation_soft_abs_max
            < self.articulation_hard_abs_max
            < self.mujoco_hitch_mechanical_abs_max
        ):
            raise ConfigurationError(
                "articulation limits must satisfy soft < hard < mechanical"
            )


@dataclass(frozen=True, slots=True)
class SimulationTiming:
    """Controller and backend integration periods."""

    controller_period: float
    kinematic_integration_step: float
    mujoco_physics_step: float
    nominal_command_delay: float

    def __post_init__(self) -> None:
        for name in (
            "controller_period",
            "kinematic_integration_step",
            "mujoco_physics_step",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0.0:
                raise ConfigurationError(f"timing.{name} must be finite and positive")
        if not isfinite(self.nominal_command_delay) or self.nominal_command_delay < 0.0:
            raise ConfigurationError(
                "timing.nominal_command_delay must be finite and non-negative"
            )
        for step_name, step in (
            ("kinematic_integration_step", self.kinematic_integration_step),
            ("mujoco_physics_step", self.mujoco_physics_step),
        ):
            ratio = self.controller_period / step
            if not isfinite(ratio) or ratio > MAX_SUBSTEPS_PER_CONTROL:
                raise ConfigurationError(
                    f"{step_name} is too small: more than"
                    f" {MAX_SUBSTEPS_PER_CONTROL} substeps per controller period"
                )
            if round(ratio) < 1 or not isclose(
                ratio, round(ratio), rel_tol=0.0, abs_tol=1e-10
            ):
                raise ConfigurationError(
                    f"controller_period must be an integer multiple of {step_name}"
                )

    @property
    def kinematic_substeps_per_control(self) -> int:
        return round(self.controller_period / self.kinematic_integration_step)

    @property
    def mujoco_substeps_per_control(self) -> int:
        return round(self.controller_period / self.mujoco_physics_step)


@dataclass(frozen=True, slots=True)
class CommandConfiguration:
    """Shared controller command schema and nominal speed target."""

    fields: tuple[str, ...]
    nominal_target_speed: float

    def __post_init__(self) -> None:
        if self.fields != ("steering_rate", "target_speed"):
            raise ConfigurationError(
                "schema version 1 command fields must be steering_rate, target_speed"
            )
        if not isfinite(self.nominal_target_speed):
            raise ConfigurationError("command.nominal_target_speed must be finite")


@dataclass(frozen=True, slots=True)
class NamedPoint3D:
    """A named semantic-site position in the neutral MuJoCo pose."""

    name: str
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigurationError("semantic site name cannot be empty")
        if not all(isfinite(value) for value in (self.x, self.y, self.z)):
            raise ConfigurationError(f"neutral site {self.name} must be finite")


@dataclass(frozen=True, slots=True)
class MujocoNames:
    """Stable MuJoCo identifiers resolved by the simulator adapter."""

    bodies: tuple[str, ...]
    joints: tuple[str, ...]
    sites: tuple[str, ...]
    actuators: tuple[str, ...]

    def __post_init__(self) -> None:
        required = {
            "bodies": {
                "tractor_body",
                "trailer_body",
                "front_left_steer_link",
                "front_right_steer_link",
                "front_left_wheel",
                "front_right_wheel",
                "rear_left_wheel",
                "rear_right_wheel",
                "trailer_left_wheel",
                "trailer_right_wheel",
            },
            "joints": {
                "tractor_free",
                "hitch_yaw",
                "front_left_steer",
                "front_right_steer",
                "front_left_wheel_spin",
                "front_right_wheel_spin",
                "rear_left_wheel_spin",
                "rear_right_wheel_spin",
                "trailer_left_wheel_spin",
                "trailer_right_wheel_spin",
            },
            "sites": {
                "tractor_rear_axle",
                "tractor_front_axle",
                "hitch",
                "trailer_axle",
                "trailer_rear_face",
                "docking_point",
            },
            "actuators": {
                "front_left_steer_position",
                "front_right_steer_position",
                "rear_left_wheel_velocity",
                "rear_right_wheel_velocity",
            },
        }
        for field_name, required_names in required.items():
            configured = set(getattr(self, field_name))
            missing = sorted(required_names - configured)
            if missing:
                raise ConfigurationError(
                    f"mujoco.required_names.{field_name} missing {missing}"
                )


@dataclass(frozen=True, slots=True)
class MujocoParameters:
    """Initial physical parameters not used by the 2D kinematic model."""

    gravity: tuple[float, float, float]
    tractor_chassis_mass: float
    trailer_body_mass: float
    wheel_mass_each: float
    contact_friction: tuple[float, float, float]
    rear_wheel_torque_each: float
    steering_torque_each: float
    required_names: MujocoNames

    def __post_init__(self) -> None:
        for name in (
            "tractor_chassis_mass",
            "trailer_body_mass",
            "wheel_mass_each",
            "rear_wheel_torque_each",
            "steering_torque_each",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0.0:
                raise ConfigurationError(f"mujoco.{name} must be finite and positive")
        if not all(isfinite(value) for value in self.gravity + self.contact_friction):
            raise ConfigurationError("MuJoCo vectors must be finite")
        if any(value < 0.0 for value in self.contact_friction):
            raise ConfigurationError("MuJoCo contact friction cannot be negative")
        # The shared contract fixes +z up with the vehicle resting on the
        # ground, so gravity has to act along -z and the ground needs grip.
        if self.gravity[2] >= 0.0 or self.gravity[0] != 0.0 or self.gravity[1] != 0.0:
            raise ConfigurationError("MuJoCo gravity must point down along -z")
        if self.contact_friction[0] <= 0.0:
            raise ConfigurationError("MuJoCo sliding friction must be positive")


@dataclass(frozen=True, slots=True)
class VehicleConfiguration:
    """Fully validated vehicle configuration loaded from one source file."""

    specification_id: str
    schema_version: int
    units: UnitSystem
    conventions: CoordinateConventions
    tractor: TractorGeometry
    trailer: TrailerGeometry
    trailer_variants: tuple[TrailerGeometry, ...]
    wheels: WheelGeometry
    neutral_pose_sites: tuple[NamedPoint3D, ...]
    limits: VehicleLimits
    timing: SimulationTiming
    command: CommandConfiguration
    mujoco: MujocoParameters
    source_path: Path
    source_fingerprint: str

    def __post_init__(self) -> None:
        if self.schema_version != CURRENT_SCHEMA_VERSION:
            raise ConfigurationError(
                f"unsupported vehicle schema_version={self.schema_version}; "
                f"expected {CURRENT_SCHEMA_VERSION}"
            )
        if not self.specification_id.strip():
            raise ConfigurationError("vehicle specification_id cannot be empty")
        names = tuple(variant.variant for variant in self.trailer_variants)
        if len(names) != len(set(names)):
            raise ConfigurationError("trailer variant names must be unique")
        if self.trailer.variant not in names:
            raise ConfigurationError("selected trailer variant is not defined")
        # Every named variant must form a valid vehicle, not only the
        # selected one, so selecting a variant later cannot fail.
        for variant in self.trailer_variants:
            try:
                VehicleGeometry(self.tractor, variant, self.wheels)
            except ValueError as error:
                raise ConfigurationError(
                    f"trailer variant {variant.variant!r} is invalid: {error}"
                ) from error
        selected = self.trailer_variant(self.trailer.variant)
        for field_name in ("hitch_to_axle", "front_overhang", "rear_overhang"):
            if not isclose(
                getattr(self.trailer, field_name), getattr(selected, field_name)
            ):
                raise ConfigurationError(
                    f"selected trailer does not match variant field {field_name}"
                )
        if not (
            -self.limits.reverse_speed_abs_max
            <= self.command.nominal_target_speed
            <= self.limits.forward_speed_max
        ):
            raise ConfigurationError("nominal target speed exceeds vehicle limits")
        # The inner wheel of an Ackermann pair reaches 90 degrees when the
        # turning radius equals half the front track; beyond that the virtual
        # steering angle has no physical wheel angles.
        steering_limit = self.limits.steering_angle_abs_max
        if steering_limit >= pi / 2.0 or (
            tan(steering_limit) * self.tractor.front_track / 2.0
            >= self.tractor.wheelbase
        ):
            raise ConfigurationError(
                "steering_angle_abs_max is not reachable by an Ackermann pair"
                " with this wheelbase and front track"
            )
        self._validate_neutral_pose_sites()

    @property
    def geometry(self) -> VehicleGeometry:
        return VehicleGeometry(self.tractor, self.trailer, self.wheels)

    @property
    def effective_fingerprint(self) -> str:
        """Fingerprint the source plus selected effective trailer variant."""

        payload = {
            "source_fingerprint": self.source_fingerprint,
            "trailer_variant": self.trailer.variant,
            "trailer_geometry": asdict(self.trailer),
        }
        return _normalized_fingerprint(payload)

    def trailer_variant(self, name: str) -> TrailerGeometry:
        for variant in self.trailer_variants:
            if variant.variant == name:
                return variant
        raise ConfigurationError(f"unknown trailer variant: {name}")

    def with_trailer_variant(self, name: str) -> VehicleConfiguration:
        """Return a validated configuration selecting another named variant."""

        trailer = self.trailer_variant(name)
        geometry = VehicleGeometry(self.tractor, trailer, self.wheels)
        state = geometry.neutral_state()
        rear_face = trailer.rear_face(state.trailer_pose)
        updated_positions = {
            "trailer_axle": (
                state.trailer_pose.x,
                state.trailer_pose.y,
                self.wheels.radius,
            ),
            "trailer_rear_face": (
                rear_face.x,
                rear_face.y,
                trailer.body_bottom_height + trailer.body_height / 2.0,
            ),
            "docking_point": (rear_face.x, rear_face.y, 0.0),
        }
        neutral_sites = tuple(
            NamedPoint3D(site.name, *updated_positions[site.name])
            if site.name in updated_positions
            else site
            for site in self.neutral_pose_sites
        )
        return replace(
            self,
            trailer=trailer,
            neutral_pose_sites=neutral_sites,
        )

    def neutral_site(self, name: str) -> NamedPoint3D:
        for site in self.neutral_pose_sites:
            if site.name == name:
                return site
        raise ConfigurationError(f"unknown neutral semantic site: {name}")

    def manifest_summary(self) -> dict[str, Any]:
        """Return stable provenance fields suitable for experiment manifests."""

        return {
            "specification_id": self.specification_id,
            "schema_version": self.schema_version,
            "source_path": str(self.source_path),
            "source_fingerprint": self.source_fingerprint,
            "effective_fingerprint": self.effective_fingerprint,
            "trailer_variant": self.trailer.variant,
        }

    def _validate_neutral_pose_sites(self) -> None:
        configured = {site.name: site for site in self.neutral_pose_sites}
        required = set(self.mujoco.required_names.sites)
        missing = sorted(required - set(configured))
        if missing:
            raise ConfigurationError(f"neutral_pose_sites missing {missing}")

        state = self.geometry.neutral_state()
        trailer = self.trailer
        expected = {
            "tractor_rear_axle": (
                state.tractor_pose.x,
                state.tractor_pose.y,
                self.wheels.radius,
            ),
            "tractor_front_axle": (
                self.tractor.front_axle(state.tractor_pose).x,
                self.tractor.front_axle(state.tractor_pose).y,
                self.wheels.radius,
            ),
            "hitch": (
                state.hitch_position.x,
                state.hitch_position.y,
                self.tractor.hitch_height,
            ),
            "trailer_axle": (
                state.trailer_pose.x,
                state.trailer_pose.y,
                self.wheels.radius,
            ),
            "trailer_rear_face": (
                trailer.rear_face(state.trailer_pose).x,
                trailer.rear_face(state.trailer_pose).y,
                trailer.body_bottom_height + trailer.body_height / 2.0,
            ),
            "docking_point": (
                trailer.rear_face(state.trailer_pose).x,
                trailer.rear_face(state.trailer_pose).y,
                0.0,
            ),
        }
        for name, expected_position in expected.items():
            actual = configured[name]
            if not all(
                isclose(value, target, rel_tol=0.0, abs_tol=1e-9)
                for value, target in zip(
                    (actual.x, actual.y, actual.z), expected_position, strict=True
                )
            ):
                raise ConfigurationError(
                    f"neutral site {name} disagrees with derived geometry: "
                    f"configured={(actual.x, actual.y, actual.z)}, "
                    f"expected={expected_position}"
                )


@dataclass(frozen=True, slots=True)
class DockConfiguration:
    """Validated loading-bay configuration with provenance."""

    schema_version: int
    units: UnitSystem
    frame_origin: str
    outward_axis: str
    left_axis: str
    up_axis: str
    target_reference: str
    geometry: DockGeometry
    source_path: Path
    source_fingerprint: str

    def __post_init__(self) -> None:
        if self.schema_version != CURRENT_SCHEMA_VERSION:
            raise ConfigurationError(
                f"unsupported dock schema_version={self.schema_version}; "
                f"expected {CURRENT_SCHEMA_VERSION}"
            )
        expected = (
            "rear_wall_center",
            "+x",
            "+y",
            "+z",
            "docking_point",
        )
        actual = (
            self.frame_origin,
            self.outward_axis,
            self.left_axis,
            self.up_axis,
            self.target_reference,
        )
        if actual != expected:
            raise ConfigurationError(
                "dock frame and target reference do not match schema version 1"
            )

    def manifest_summary(self) -> dict[str, Any]:
        return {
            "specification_id": self.geometry.specification_id,
            "schema_version": self.schema_version,
            "source_path": str(self.source_path),
            "source_fingerprint": self.source_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class FullRigFinishConfiguration:
    """Graded alignment credit and terminal full-rig parking criteria."""

    envelope_depth_m: float
    tractor_heading_tolerance_deg: float
    articulation_tolerance_deg: float
    shaping_angle_scale_deg: float
    shaping_reward: float
    completion_bonus: float

    def __post_init__(self) -> None:
        for name in (
            "envelope_depth_m",
            "tractor_heading_tolerance_deg",
            "articulation_tolerance_deg",
            "shaping_angle_scale_deg",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0.0:
                raise ConfigurationError(f"full_rig_finish.{name} must be positive")
        for name in ("shaping_reward", "completion_bonus"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.0:
                raise ConfigurationError(f"full_rig_finish.{name} must be nonnegative")


@dataclass(frozen=True, slots=True)
class DockingTaskConfiguration:
    """Versioned Gymnasium scenario, observation, episode, and reward settings."""

    specification_id: str = "gymnasium-docking-v1"
    schema_version: int = CURRENT_SCHEMA_VERSION
    start_standoff: float = 4.0
    workspace_lateral_half_width: float = 5.0
    workspace_rear_padding: float = 2.0
    workspace_front_padding: float = 3.0
    workspace_outward_limit: float | None = None
    max_episode_steps: int = 600
    preview_distances: tuple[float, ...] = (0.5, 1.0, 2.0)
    reward_progress: float = 10.0
    gaussian_tracking_weights: tuple[float, ...] = ()
    gaussian_alignment_penalty: float | None = None
    progress_tracking_scale: float | None = None
    balanced_tracking: bool = False
    progress_heading_gate_deg: tuple[float, ...] = ()
    reward_near_dock: float = 0.0
    reward_dock_proximity: float = 0.0
    dock_proximity_radius_m: float = 2.0
    full_rig_finish: FullRigFinishConfiguration | None = None
    lateral_quadratic_until_m: float | None = None
    reward_dock_position_error: float = 0.0
    reward_time: float = 0.01
    reward_lateral_error: float = 0.5
    reward_heading_error: float = 0.2
    reward_lateral_improvement: float = 0.0
    reward_lateral_deviation_multiplier: float = 2.0
    reward_heading_improvement: float = 0.0
    reward_articulation: float = 0.15
    reward_steering_rate: float = 0.02
    reward_success: float = 100.0
    reward_collision: float = 100.0
    reward_jackknife: float = 100.0
    reward_out_of_bounds: float = 50.0
    # Optional terms, all off by default so existing task files are unchanged.
    clearance_rays: int = 0
    """Range readings per body added to the observation; 0 adds none."""
    clearance_range: float = 10.0
    """Longest range reading in metres; also its normalization."""
    reward_stall: float = 0.0
    """Penalty applied once when the stall cut-off ends an episode, so that
    standing still is not a cheaper way to fail than a jackknife."""
    stall_steps: int = 0
    """Consecutive control steps without new progress along the route after
    which the episode is cut short as a time limit; 0 disables the check."""
    observation_lateral_scale: float = 0.0
    """Metres that map to 1 for the lateral-error observations.  Zero keeps
    the original normalization by the bay width."""
    observation_distance_scale: float = 0.0
    """Metres that map to 1 for preview points and along-route distances.
    Zero keeps the original normalization by the route length."""
    reward_clearance: float = 0.0
    """Weight of the penalty for a body closer to an obstacle than
    ``clearance_safe_distance``."""
    clearance_safe_distance: float = 1.0
    reward_articulation_soft: float = 0.0
    """Weight of the extra penalty once articulation passes the soft limit."""
    reward_wrong_direction: float = 0.0
    """Weight of the penalty for driving against the route's direction."""
    reward_speed_change: float = 0.0
    """Weight of the penalty on changes of the speed command."""
    reward_approach_speed: float = 0.0
    """Weight of the penalty on speed above the approach envelope near the
    dock (squared excess in m/s, per control step)."""
    approach_speed_floor: float = 0.3
    """Speed in m/s the approach envelope allows at the docking point."""
    approach_speed_distance: float = 4.0
    """Distance in metres from the docking point at which the envelope
    reaches the vehicle's speed limit."""
    lateral_error_saturation: float = 0.0
    """Largest normalized lateral error the lateral penalty counts; beyond it
    the penalty stays constant.  Zero leaves the penalty unbounded."""
    source_path: Path | None = None
    source_fingerprint: str = "unversioned"

    def __post_init__(self) -> None:
        if self.schema_version != CURRENT_SCHEMA_VERSION:
            raise ConfigurationError("unsupported docking-task schema version")
        if not self.specification_id.strip():
            raise ConfigurationError("task specification_id cannot be empty")
        positive = (
            "start_standoff",
            "workspace_lateral_half_width",
            "workspace_front_padding",
        )
        rewards = (
            "reward_progress",
            "reward_near_dock",
            "reward_dock_proximity",
            "reward_dock_position_error",
            "reward_time",
            "reward_lateral_error",
            "reward_heading_error",
            "reward_lateral_improvement",
            "reward_lateral_deviation_multiplier",
            "reward_heading_improvement",
            "reward_articulation",
            "reward_steering_rate",
            "reward_success",
            "reward_collision",
            "reward_jackknife",
            "reward_out_of_bounds",
            "reward_clearance",
            "reward_articulation_soft",
            "reward_wrong_direction",
            "reward_speed_change",
            "reward_approach_speed",
            "reward_stall",
            "lateral_error_saturation",
            "observation_lateral_scale",
            "observation_distance_scale",
        )
        if isinstance(self.clearance_rays, bool) or not isinstance(
            self.clearance_rays, int
        ):
            raise ConfigurationError("clearance_rays must be a whole number")
        if not 0 <= self.clearance_rays <= 64:
            raise ConfigurationError("clearance_rays must be between 0 and 64")
        if (
            isinstance(self.stall_steps, bool)
            or not isinstance(self.stall_steps, int)
            or self.stall_steps < 0
        ):
            raise ConfigurationError("stall_steps must be a whole number, 0 or more")
        strictly_positive = (
            *positive,
            "clearance_range",
            "clearance_safe_distance",
            "approach_speed_distance",
        )
        if not isfinite(self.approach_speed_floor) or self.approach_speed_floor < 0.0:
            raise ConfigurationError("approach_speed_floor has an invalid value")
        for name in strictly_positive + rewards:
            value = getattr(self, name)
            invalid = not isfinite(value) or value < 0.0
            if invalid or (name in strictly_positive and value == 0.0):
                raise ConfigurationError(f"{name} has an invalid value")
        if self.reward_lateral_deviation_multiplier < 1.0:
            raise ConfigurationError(
                "reward_lateral_deviation_multiplier must be at least 1"
            )
        if (
            not isfinite(self.dock_proximity_radius_m)
            or self.dock_proximity_radius_m <= 0.0
        ):
            raise ConfigurationError(
                "dock_proximity_radius_m must be finite and positive"
            )
        weights = self.gaussian_tracking_weights
        if weights and (
            len(weights) != 3
            or any(not isfinite(weight) or weight <= 0.0 for weight in weights)
        ):
            raise ConfigurationError(
                "gaussian_tracking_weights requires three finite positive weights"
            )
        alignment_penalty = self.gaussian_alignment_penalty
        if alignment_penalty is not None and (
            not weights or not isfinite(alignment_penalty) or alignment_penalty < 0.0
        ):
            raise ConfigurationError(
                "gaussian_alignment_penalty requires Gaussian weights and "
                "a nonnegative finite coefficient"
            )
        if self.progress_tracking_scale is not None and (
            not isfinite(self.progress_tracking_scale)
            or self.progress_tracking_scale <= 0.0
        ):
            raise ConfigurationError(
                "progress_tracking_scale must be finite and positive"
            )
        if not isinstance(self.balanced_tracking, bool):
            raise ConfigurationError("balanced_tracking must be boolean")
        if self.balanced_tracking and self.progress_tracking_scale is None:
            raise ConfigurationError(
                "balanced_tracking requires progress_tracking_scale"
            )
        if self.lateral_quadratic_until_m is not None and (
            not isfinite(self.lateral_quadratic_until_m)
            or self.lateral_quadratic_until_m <= 0.0
            or self.progress_tracking_scale is None
        ):
            raise ConfigurationError(
                "lateral_quadratic_until_m requires a positive distance "
                "and progress_tracking_scale"
            )
        if self.progress_heading_gate_deg:
            gate = self.progress_heading_gate_deg
            if len(gate) != 2 or not 0.0 <= gate[0] < gate[1] <= 180.0:
                raise ConfigurationError(
                    "progress_heading_gate_deg requires ordered angles in [0, 180]"
                )
        if not isfinite(self.workspace_rear_padding) or self.workspace_rear_padding < 0:
            raise ConfigurationError("workspace_rear_padding has an invalid value")
        if self.workspace_outward_limit is not None and (
            not isfinite(self.workspace_outward_limit)
            or self.workspace_outward_limit <= 0.0
        ):
            raise ConfigurationError("workspace_outward_limit has an invalid value")
        if self.max_episode_steps <= 0:
            raise ConfigurationError("max_episode_steps must be positive")
        if not self.preview_distances or any(
            not isfinite(value) or value < 0.0 for value in self.preview_distances
        ):
            raise ConfigurationError(
                "preview_distances must be non-empty, finite, and non-negative"
            )

    def manifest_summary(self) -> dict[str, Any]:
        return {
            "specification_id": self.specification_id,
            "schema_version": self.schema_version,
            "source_path": None if self.source_path is None else str(self.source_path),
            "source_fingerprint": self.source_fingerprint,
        }


def _load_units(data: Mapping[str, Any], *, vehicle: bool) -> UnitSystem:
    expected = {"length", "angle", "time", "mass"} if vehicle else {"length", "angle"}
    _exact_keys(data, expected, "units")
    return UnitSystem(
        length=_text(data["length"], "units.length"),
        angle=_text(data["angle"], "units.angle"),
        time=_text(data["time"], "units.time") if vehicle else None,
        mass=_text(data["mass"], "units.mass") if vehicle else None,
    )


def _load_tractor(data: Mapping[str, Any]) -> TractorGeometry:
    expected = {
        "wheelbase",
        "front_overhang",
        "rear_overhang",
        "body_width",
        "front_track",
        "rear_track",
        "body_height",
        "body_bottom_height",
        "hitch_offset",
        "collision_footprint_from_rear_axle",
    }
    _exact_keys(data, expected, "tractor")
    hitch = _mapping(data["hitch_offset"], "tractor.hitch_offset")
    _exact_keys(hitch, {"longitudinal", "lateral", "height"}, "tractor.hitch_offset")
    footprint = _mapping(
        data["collision_footprint_from_rear_axle"],
        "tractor.collision_footprint_from_rear_axle",
    )
    _exact_keys(footprint, {"x", "y"}, "tractor.collision_footprint_from_rear_axle")
    try:
        return TractorGeometry(
            wheelbase=_number(data["wheelbase"], "tractor.wheelbase"),
            front_overhang=_number(data["front_overhang"], "tractor.front_overhang"),
            rear_overhang=_number(data["rear_overhang"], "tractor.rear_overhang"),
            body_width=_number(data["body_width"], "tractor.body_width"),
            front_track=_number(data["front_track"], "tractor.front_track"),
            rear_track=_number(data["rear_track"], "tractor.rear_track"),
            body_height=_number(data["body_height"], "tractor.body_height"),
            body_bottom_height=_number(
                data["body_bottom_height"], "tractor.body_bottom_height"
            ),
            hitch_longitudinal=_number(
                hitch["longitudinal"], "tractor.hitch_offset.longitudinal"
            ),
            hitch_lateral=_number(hitch["lateral"], "tractor.hitch_offset.lateral"),
            hitch_height=_number(hitch["height"], "tractor.hitch_offset.height"),
            footprint_x=_bounds(
                footprint["x"], "tractor.collision_footprint_from_rear_axle.x"
            ),
            footprint_y=_bounds(
                footprint["y"], "tractor.collision_footprint_from_rear_axle.y"
            ),
        )
    except ValueError as error:
        raise ConfigurationError(f"invalid tractor geometry: {error}") from error


def _load_trailer(data: Mapping[str, Any]) -> TrailerGeometry:
    expected = {
        "variant",
        "hitch_to_axle",
        "front_overhang",
        "rear_overhang",
        "body_width",
        "axle_track",
        "body_height",
        "body_bottom_height",
        "collision_footprint_from_axle",
    }
    _exact_keys(data, expected, "trailer")
    footprint = _mapping(
        data["collision_footprint_from_axle"],
        "trailer.collision_footprint_from_axle",
    )
    _exact_keys(footprint, {"x", "y"}, "trailer.collision_footprint_from_axle")
    try:
        return TrailerGeometry(
            variant=_text(data["variant"], "trailer.variant"),
            hitch_to_axle=_number(data["hitch_to_axle"], "trailer.hitch_to_axle"),
            front_overhang=_number(data["front_overhang"], "trailer.front_overhang"),
            rear_overhang=_number(data["rear_overhang"], "trailer.rear_overhang"),
            body_width=_number(data["body_width"], "trailer.body_width"),
            axle_track=_number(data["axle_track"], "trailer.axle_track"),
            body_height=_number(data["body_height"], "trailer.body_height"),
            body_bottom_height=_number(
                data["body_bottom_height"], "trailer.body_bottom_height"
            ),
            footprint_x=_bounds(
                footprint["x"], "trailer.collision_footprint_from_axle.x"
            ),
            footprint_y=_bounds(
                footprint["y"], "trailer.collision_footprint_from_axle.y"
            ),
        )
    except ValueError as error:
        raise ConfigurationError(f"invalid trailer geometry: {error}") from error


def _load_variants(
    data: Mapping[str, Any], base: TrailerGeometry
) -> tuple[TrailerGeometry, ...]:
    variants: list[TrailerGeometry] = []
    for name, raw_variant in data.items():
        values = _mapping(raw_variant, f"trailer_variants.{name}")
        _exact_keys(
            values,
            {"hitch_to_axle", "front_overhang", "rear_overhang"},
            f"trailer_variants.{name}",
        )
        hitch_to_axle = _number(
            values["hitch_to_axle"], f"trailer_variants.{name}.hitch_to_axle"
        )
        front_overhang = _number(
            values["front_overhang"], f"trailer_variants.{name}.front_overhang"
        )
        rear_overhang = _number(
            values["rear_overhang"], f"trailer_variants.{name}.rear_overhang"
        )
        try:
            variants.append(
                TrailerGeometry(
                    variant=name,
                    hitch_to_axle=hitch_to_axle,
                    front_overhang=front_overhang,
                    rear_overhang=rear_overhang,
                    body_width=base.body_width,
                    axle_track=base.axle_track,
                    body_height=base.body_height,
                    body_bottom_height=base.body_bottom_height,
                    footprint_x=Bounds1D(
                        -rear_overhang, hitch_to_axle + front_overhang
                    ),
                    footprint_y=Bounds1D(-base.body_width / 2.0, base.body_width / 2.0),
                )
            )
        except ValueError as error:
            raise ConfigurationError(
                f"invalid trailer variant {name}: {error}"
            ) from error
    if not variants:
        raise ConfigurationError("trailer_variants must define at least one variant")
    return tuple(variants)


def _load_mujoco(data: Mapping[str, Any]) -> MujocoParameters:
    _exact_keys(
        data,
        {"gravity", "masses", "contact_friction", "actuator_limits", "required_names"},
        "mujoco",
    )
    masses = _mapping(data["masses"], "mujoco.masses")
    _exact_keys(
        masses,
        {"tractor_chassis", "trailer_body", "wheel_each"},
        "mujoco.masses",
    )
    actuator_limits = _mapping(data["actuator_limits"], "mujoco.actuator_limits")
    _exact_keys(
        actuator_limits,
        {"rear_wheel_torque_each", "steering_torque_each"},
        "mujoco.actuator_limits",
    )
    names = _mapping(data["required_names"], "mujoco.required_names")
    _exact_keys(
        names,
        {"bodies", "joints", "sites", "actuators"},
        "mujoco.required_names",
    )
    return MujocoParameters(
        gravity=_number_sequence(data["gravity"], 3, "mujoco.gravity"),  # type: ignore[arg-type]
        tractor_chassis_mass=_number(
            masses["tractor_chassis"], "mujoco.masses.tractor_chassis"
        ),
        trailer_body_mass=_number(masses["trailer_body"], "mujoco.masses.trailer_body"),
        wheel_mass_each=_number(masses["wheel_each"], "mujoco.masses.wheel_each"),
        contact_friction=_number_sequence(
            data["contact_friction"], 3, "mujoco.contact_friction"
        ),  # type: ignore[arg-type]
        rear_wheel_torque_each=_number(
            actuator_limits["rear_wheel_torque_each"],
            "mujoco.actuator_limits.rear_wheel_torque_each",
        ),
        steering_torque_each=_number(
            actuator_limits["steering_torque_each"],
            "mujoco.actuator_limits.steering_torque_each",
        ),
        required_names=MujocoNames(
            bodies=_string_sequence(names["bodies"], "mujoco.required_names.bodies"),
            joints=_string_sequence(names["joints"], "mujoco.required_names.joints"),
            sites=_string_sequence(names["sites"], "mujoco.required_names.sites"),
            actuators=_string_sequence(
                names["actuators"], "mujoco.required_names.actuators"
            ),
        ),
    )


def load_vehicle_configuration(path: str | Path) -> VehicleConfiguration:
    """Load and strictly validate a schema-version-1 vehicle YAML file."""

    data, resolved = _read_yaml(path)
    expected = {
        "specification_id",
        "schema_version",
        "units",
        "conventions",
        "tractor",
        "trailer",
        "trailer_variants",
        "wheels",
        "neutral_pose_sites",
        "limits",
        "timing",
        "command",
        "mujoco",
    }
    _exact_keys(data, expected, "vehicle")

    conventions = _mapping(data["conventions"], "conventions")
    _exact_keys(
        conventions,
        {
            "body_forward_axis",
            "body_left_axis",
            "world_up_axis",
            "positive_yaw",
            "positive_steering",
            "positive_speed",
            "articulation",
        },
        "conventions",
    )
    wheels = _mapping(data["wheels"], "wheels")
    _exact_keys(wheels, {"radius", "width"}, "wheels")
    limits = _mapping(data["limits"], "limits")
    limit_fields = {
        "steering_angle_abs_max",
        "steering_rate_abs_max",
        "forward_speed_max",
        "reverse_speed_abs_max",
        "longitudinal_acceleration_abs_max",
        "articulation_soft_abs_max",
        "articulation_hard_abs_max",
        "mujoco_hitch_mechanical_abs_max",
    }
    _exact_keys(limits, limit_fields, "limits")
    timing = _mapping(data["timing"], "timing")
    timing_fields = {
        "controller_period",
        "kinematic_integration_step",
        "mujoco_physics_step",
        "nominal_command_delay",
    }
    _exact_keys(timing, timing_fields, "timing")
    command = _mapping(data["command"], "command")
    _exact_keys(command, {"fields", "nominal_target_speed"}, "command")

    tractor = _load_tractor(_mapping(data["tractor"], "tractor"))
    trailer = _load_trailer(_mapping(data["trailer"], "trailer"))
    variants = _load_variants(
        _mapping(data["trailer_variants"], "trailer_variants"), trailer
    )

    neutral_data = _mapping(data["neutral_pose_sites"], "neutral_pose_sites")
    neutral_sites = tuple(
        NamedPoint3D(name, *_number_sequence(value, 3, f"neutral_pose_sites.{name}"))
        for name, value in neutral_data.items()
    )
    if len(neutral_sites) != len({site.name for site in neutral_sites}):
        raise ConfigurationError("neutral_pose_sites contains duplicate names")

    try:
        return VehicleConfiguration(
            specification_id=_text(data["specification_id"], "specification_id"),
            schema_version=_integer(data["schema_version"], "schema_version"),
            units=_load_units(_mapping(data["units"], "units"), vehicle=True),
            conventions=CoordinateConventions(
                **{
                    name: _text(value, f"conventions.{name}")
                    for name, value in conventions.items()
                }
            ),
            tractor=tractor,
            trailer=trailer,
            trailer_variants=variants,
            wheels=WheelGeometry(
                radius=_number(wheels["radius"], "wheels.radius"),
                width=_number(wheels["width"], "wheels.width"),
            ),
            neutral_pose_sites=neutral_sites,
            limits=VehicleLimits(
                **{
                    name: _number(value, f"limits.{name}")
                    for name, value in limits.items()
                }
            ),
            timing=SimulationTiming(
                **{
                    name: _number(value, f"timing.{name}")
                    for name, value in timing.items()
                }
            ),
            command=CommandConfiguration(
                fields=_string_sequence(command["fields"], "command.fields"),
                nominal_target_speed=_number(
                    command["nominal_target_speed"], "command.nominal_target_speed"
                ),
            ),
            mujoco=_load_mujoco(_mapping(data["mujoco"], "mujoco")),
            source_path=resolved,
            source_fingerprint=_normalized_fingerprint(data),
        )
    except (TypeError, ValueError, OverflowError) as error:
        if isinstance(error, ConfigurationError):
            raise
        raise ConfigurationError(f"invalid vehicle configuration: {error}") from error


def load_dock_configuration(path: str | Path) -> DockConfiguration:
    """Load and strictly validate a schema-version-1 loading-dock YAML file."""

    data, resolved = _read_yaml(path)
    _exact_keys(
        data,
        {
            "specification_id",
            "schema_version",
            "units",
            "dock_frame",
            "bay",
            "target",
            "success_tolerances",
        },
        "dock",
    )
    frame = _mapping(data["dock_frame"], "dock_frame")
    _exact_keys(frame, {"origin", "outward_axis", "left_axis", "up_axis"}, "dock_frame")
    bay = _mapping(data["bay"], "bay")
    bay_fields = {
        "interior_width",
        "interior_depth",
        "wall_thickness",
        "wall_height",
        "collision_margin",
    }
    if "walls_enabled" in bay:
        bay_fields.add("walls_enabled")
    _exact_keys(
        bay,
        bay_fields,
        "bay",
    )
    target = _mapping(data["target"], "target")
    _exact_keys(target, {"reference", "position", "trailer_yaw"}, "target")
    tolerances = _mapping(data["success_tolerances"], "success_tolerances")
    _exact_keys(
        tolerances,
        {
            "longitudinal",
            "lateral",
            "trailer_yaw",
            "require_no_collision",
            "require_articulation_below_hard_limit",
            "require_complete_trailer_inside_bay",
        },
        "success_tolerances",
    )
    target_x, target_y = _number_sequence(target["position"], 2, "target.position")
    try:
        geometry = DockGeometry(
            specification_id=_text(data["specification_id"], "specification_id"),
            interior_width=_number(bay["interior_width"], "bay.interior_width"),
            interior_depth=_number(bay["interior_depth"], "bay.interior_depth"),
            wall_thickness=_number(bay["wall_thickness"], "bay.wall_thickness"),
            wall_height=_number(bay["wall_height"], "bay.wall_height"),
            walls_enabled=_boolean(bay.get("walls_enabled", True), "bay.walls_enabled"),
            collision_margin=_number(bay["collision_margin"], "bay.collision_margin"),
            target_position=Point2D(target_x, target_y),
            target_trailer_yaw=wrap_angle(
                _number(target["trailer_yaw"], "target.trailer_yaw")
            ),
            longitudinal_tolerance=_number(
                tolerances["longitudinal"], "success_tolerances.longitudinal"
            ),
            lateral_tolerance=_number(
                tolerances["lateral"], "success_tolerances.lateral"
            ),
            trailer_yaw_tolerance=_number(
                tolerances["trailer_yaw"], "success_tolerances.trailer_yaw"
            ),
            require_no_collision=_boolean(
                tolerances["require_no_collision"],
                "success_tolerances.require_no_collision",
            ),
            require_articulation_below_hard_limit=_boolean(
                tolerances["require_articulation_below_hard_limit"],
                "success_tolerances.require_articulation_below_hard_limit",
            ),
            require_complete_trailer_inside_bay=_boolean(
                tolerances["require_complete_trailer_inside_bay"],
                "success_tolerances.require_complete_trailer_inside_bay",
            ),
        )
        return DockConfiguration(
            schema_version=_integer(data["schema_version"], "schema_version"),
            units=_load_units(_mapping(data["units"], "units"), vehicle=False),
            frame_origin=_text(frame["origin"], "dock_frame.origin"),
            outward_axis=_text(frame["outward_axis"], "dock_frame.outward_axis"),
            left_axis=_text(frame["left_axis"], "dock_frame.left_axis"),
            up_axis=_text(frame["up_axis"], "dock_frame.up_axis"),
            target_reference=_text(target["reference"], "target.reference"),
            geometry=geometry,
            source_path=resolved,
            source_fingerprint=_normalized_fingerprint(data),
        )
    except (TypeError, ValueError, OverflowError) as error:
        if isinstance(error, ConfigurationError):
            raise
        raise ConfigurationError(f"invalid dock configuration: {error}") from error


def load_docking_task_configuration(path: str | Path) -> DockingTaskConfiguration:
    """Load strict scenario, observation, episode, and reward task settings."""

    data, resolved = _read_yaml(path)
    _exact_keys(
        data,
        {
            "specification_id",
            "schema_version",
            "scenario",
            "episode",
            "observation",
            "reward",
        },
        "docking_task",
    )
    scenario = _mapping(data["scenario"], "scenario")
    scenario_fields = {
        "start_standoff",
        "workspace_lateral_half_width",
        "workspace_rear_padding",
        "workspace_front_padding",
    }
    if "workspace_outward_limit" in scenario:
        scenario_fields.add("workspace_outward_limit")
    _exact_keys(scenario, scenario_fields, "scenario")
    episode = _mapping(data["episode"], "episode")
    _exact_keys(episode, {"max_steps"} | ({"stall_steps"} & set(episode)), "episode")
    observation = _mapping(data["observation"], "observation")
    observation_fields = {"preview_distances"}
    observation_fields.update(
        {"clearance_rays", "clearance_range", "lateral_scale", "distance_scale"}
        & set(observation)
    )
    _exact_keys(observation, observation_fields, "observation")
    reward = _mapping(data["reward"], "reward")
    reward_fields = {
        "progress",
        "time",
        "lateral_error",
        "heading_error",
        "articulation",
        "steering_rate",
        "success",
        "collision",
        "jackknife",
        "out_of_bounds",
    }
    improvement_fields = {
        "lateral_improvement",
        "lateral_deviation_multiplier",
        "heading_improvement",
    }
    specification_id = _text(data["specification_id"], "specification_id")
    if specification_id == "gymnasium-docking-v2":
        reward_fields.update(improvement_fields)
    else:
        # Later task files may use the improvement terms; version 1 files
        # simply do not list them.
        reward_fields.update(improvement_fields & set(reward))
    if "progress_tracking_scale" in reward:
        reward_fields.add("progress_tracking_scale")
    optional_terms = {
        "clearance": "reward_clearance",
        "clearance_safe_distance": "clearance_safe_distance",
        "articulation_soft": "reward_articulation_soft",
        "wrong_direction": "reward_wrong_direction",
        "speed_change": "reward_speed_change",
        "approach_speed": "reward_approach_speed",
        "approach_speed_floor": "approach_speed_floor",
        "approach_speed_distance": "approach_speed_distance",
        "stall": "reward_stall",
        "lateral_error_saturation": "lateral_error_saturation",
    }
    reward_fields.update(set(optional_terms) & set(reward))
    extras: dict[str, Any] = {
        field_name: _number(reward[key], f"reward.{key}")
        for key, field_name in optional_terms.items()
        if key in reward
    }
    if "clearance_rays" in observation:
        extras["clearance_rays"] = _integer(
            observation["clearance_rays"], "observation.clearance_rays"
        )
    if "clearance_range" in observation:
        extras["clearance_range"] = _number(
            observation["clearance_range"], "observation.clearance_range"
        )
    if "stall_steps" in episode:
        extras["stall_steps"] = _integer(episode["stall_steps"], "episode.stall_steps")
    for key in ("lateral_scale", "distance_scale"):
        if key in observation:
            extras[f"observation_{key}"] = _number(
                observation[key], f"observation.{key}"
            )
    if "balanced_tracking" in reward:
        reward_fields.add("balanced_tracking")
    reward_fields.update(
        reward.keys()
        & {
            "progress_heading_gate_deg",
            "near_dock",
            "lateral_quadratic_until_m",
            "dock_position_error",
            "gaussian_tracking_weights",
            "gaussian_alignment_penalty",
            "dock_proximity",
            "dock_proximity_radius_m",
            "full_rig_finish",
        }
    )
    _exact_keys(reward, reward_fields, "reward")
    full_rig_finish = None
    if "full_rig_finish" in reward:
        location = "reward.full_rig_finish"
        finish = _mapping(reward["full_rig_finish"], location)
        keys = {
            "envelope_depth_m",
            "tractor_heading_tolerance_deg",
            "articulation_tolerance_deg",
            "shaping_angle_scale_deg",
            "shaping_reward",
            "completion_bonus",
        }
        _exact_keys(finish, keys, location)
        full_rig_finish = FullRigFinishConfiguration(
            **{key: _number(finish[key], f"{location}.{key}") for key in keys}
        )
    previews = _numbers(
        observation["preview_distances"], "observation.preview_distances"
    )
    return DockingTaskConfiguration(
        specification_id=specification_id,
        schema_version=_integer(data["schema_version"], "schema_version"),
        start_standoff=_number(scenario["start_standoff"], "scenario.start_standoff"),
        workspace_lateral_half_width=_number(
            scenario["workspace_lateral_half_width"],
            "scenario.workspace_lateral_half_width",
        ),
        workspace_rear_padding=_number(
            scenario["workspace_rear_padding"], "scenario.workspace_rear_padding"
        ),
        workspace_front_padding=_number(
            scenario["workspace_front_padding"], "scenario.workspace_front_padding"
        ),
        workspace_outward_limit=(
            _number(
                scenario["workspace_outward_limit"],
                "scenario.workspace_outward_limit",
            )
            if "workspace_outward_limit" in scenario
            else None
        ),
        max_episode_steps=_integer(episode["max_steps"], "episode.max_steps"),
        preview_distances=previews,
        reward_progress=_number(reward["progress"], "reward.progress"),
        gaussian_tracking_weights=_numbers(
            reward.get("gaussian_tracking_weights", []),
            "reward.gaussian_tracking_weights",
        ),
        gaussian_alignment_penalty=(
            _number(
                reward["gaussian_alignment_penalty"],
                "reward.gaussian_alignment_penalty",
            )
            if "gaussian_alignment_penalty" in reward
            else None
        ),
        progress_tracking_scale=(
            _number(reward["progress_tracking_scale"], "reward.progress_tracking_scale")
            if "progress_tracking_scale" in reward
            else None
        ),
        reward_time=_number(reward["time"], "reward.time"),
        balanced_tracking=_boolean(
            reward.get("balanced_tracking", False), "reward.balanced_tracking"
        ),
        progress_heading_gate_deg=_numbers(
            reward.get("progress_heading_gate_deg", []),
            "reward.progress_heading_gate_deg",
        ),
        reward_near_dock=_number(reward.get("near_dock", 0.0), "reward.near_dock"),
        reward_dock_proximity=_number(
            reward.get("dock_proximity", 0.0), "reward.dock_proximity"
        ),
        dock_proximity_radius_m=_number(
            reward.get("dock_proximity_radius_m", 2.0), "reward.dock_proximity_radius_m"
        ),
        full_rig_finish=full_rig_finish,
        lateral_quadratic_until_m=(
            _number(
                reward["lateral_quadratic_until_m"], "reward.lateral_quadratic_until_m"
            )
            if "lateral_quadratic_until_m" in reward
            else None
        ),
        reward_dock_position_error=_number(
            reward.get("dock_position_error", 0.0), "reward.dock_position_error"
        ),
        reward_lateral_error=_number(reward["lateral_error"], "reward.lateral_error"),
        reward_heading_error=_number(reward["heading_error"], "reward.heading_error"),
        reward_lateral_improvement=(
            _number(reward["lateral_improvement"], "reward.lateral_improvement")
            if "lateral_improvement" in reward
            else 0.0
        ),
        reward_lateral_deviation_multiplier=(
            _number(
                reward["lateral_deviation_multiplier"],
                "reward.lateral_deviation_multiplier",
            )
            if "lateral_deviation_multiplier" in reward
            else 2.0
        ),
        reward_heading_improvement=(
            _number(reward["heading_improvement"], "reward.heading_improvement")
            if "heading_improvement" in reward
            else 0.0
        ),
        reward_articulation=_number(reward["articulation"], "reward.articulation"),
        reward_steering_rate=_number(reward["steering_rate"], "reward.steering_rate"),
        reward_success=_number(reward["success"], "reward.success"),
        reward_collision=_number(reward["collision"], "reward.collision"),
        reward_jackknife=_number(reward["jackknife"], "reward.jackknife"),
        reward_out_of_bounds=_number(reward["out_of_bounds"], "reward.out_of_bounds"),
        source_path=resolved,
        source_fingerprint=_normalized_fingerprint(data),
        **extras,
    )
