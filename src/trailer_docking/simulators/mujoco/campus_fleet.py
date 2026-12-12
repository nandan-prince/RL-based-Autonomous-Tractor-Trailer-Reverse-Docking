"""Independent tractor-semitrailers sharing one physical campus and clock."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from xml.etree import ElementTree as ET

import mujoco

from trailer_docking.controllers.base import ControllerContext
from trailer_docking.core.state import (
    Point2D,
    Pose2D,
    VehicleCommand,
    VehicleState,
    wrap_angle,
)
from trailer_docking.environments.campus import CampusDockingEnv, StartTail
from trailer_docking.environments.docking_env import ActionArray
from trailer_docking.observations import FloatArray
from trailer_docking.safety.collision import polygons_intersect
from trailer_docking.simulators.mujoco.adapter import MujocoSimulator
from trailer_docking.simulators.mujoco.builder import (
    TRACTOR_COLLISION_GEOM,
    TRAILER_COLLISION_GEOM,
    build_scene_xml,
)
from trailer_docking.simulators.mujoco.service_center import (
    _hide_replaced_dock_and_obstacles,
)
from trailer_docking.simulators.mujoco.service_center_campus import (
    CampusServiceCenter,
    style_campus,
)


@dataclass(frozen=True)
class RigAssignment:
    door: int
    start_tail: StartTail | None = None


class _DoorFramePlant:
    """Read one shared model's state in the local coordinates of its task."""

    def __init__(
        self,
        rig: MujocoSimulator,
        world: CampusServiceCenter,
        local: CampusServiceCenter,
    ) -> None:
        self.rig, self.world, self.local = rig, world, local

    def _pose(self, pose: Pose2D) -> Pose2D:
        xy = self.local.to_dock(self.world.to_site(pose.position))
        return Pose2D(
            xy.x,
            xy.y,
            wrap_angle(pose.yaw + self.world.frame_yaw - self.local.frame_yaw),
        )

    @property
    def state(self) -> VehicleState:
        state = self.rig.state
        return replace(
            state,
            tractor_pose=self._pose(state.tractor_pose),
            trailer_pose=self._pose(state.trailer_pose),
            hitch_position=self.local.to_dock(self.world.to_site(state.hitch_position)),
        )

    @property
    def applied_command(self) -> VehicleCommand:
        return self.rig.applied_command

    @property
    def controller_period(self) -> float:
        return self.rig.controller_period

    def reset(self, *args: object, **kwargs: object) -> VehicleState:
        raise RuntimeError("reset the whole campus fleet")

    def step(self, command: VehicleCommand) -> VehicleState:
        raise RuntimeError("step the whole campus fleet")


class CampusFleet:
    """Routes are planned against static geometry. Callers supply each action."""

    def __init__(
        self,
        assignments: tuple[RigAssignment, ...] = (RigAssignment(10), RigAssignment(30)),
    ) -> None:
        doors = tuple(assignment.door for assignment in assignments)
        if not doors or len(set(doors)) != len(doors):
            raise ValueError(
                "assign at least one rig, with a distinct free door per rig"
            )
        self.tasks = {
            spec.door: CampusDockingEnv(
                door=spec.door, start_tail=spec.start_tail, assigned_doors=doors
            )
            for spec in assignments
        }
        first = self.tasks[doors[0]]
        self.world = first.campus
        self.vehicle = first.vehicle
        self._initial_states = {door: task.state for door, task in self.tasks.items()}
        self._kinematic = {door: task.simulator for door, task in self.tasks.items()}
        scene = ET.fromstring(
            build_scene_xml(first.vehicle, first.dock, obstacles=first.obstacles)
        )
        style_campus(
            scene, self.world, first.vehicle, first.dock, True, assigned_doors=doors
        )
        world, actuators = scene.find("worldbody"), scene.find("actuator")
        assert world is not None and actuators is not None
        _hide_replaced_dock_and_obstacles(world, len(first.obstacles))
        template = world.find("body[@name='tractor_body']")
        assert template is not None
        original_controls = tuple(actuators)
        world.remove(template)
        actuators.clear()
        contacts = ET.SubElement(scene, "contact")
        colors = ("0.1 0.65 1 1", "1 0.4 0.1 1", "0.65 0.2 1 1")
        for index, (door, task) in enumerate(self.tasks.items()):
            prefix = self._prefix(door)
            body = deepcopy(template)
            world.append(body)
            for element in body.iter():
                if "name" in element.attrib:
                    element.set("name", prefix + element.attrib["name"])
                if element.get("class") == "chassis":
                    element.set("conaffinity", "2")
            ET.SubElement(
                contacts,
                "exclude",
                body1=prefix + "tractor_body",
                body2=prefix + "trailer_body",
            )
            for original in original_controls:
                control = deepcopy(original)
                for attribute in ("name", "joint"):
                    control.set(attribute, prefix + control.attrib[attribute])
                actuators.append(control)
            points = self._route_in_world(task)
            color = colors[index % len(colors)]
            for i, (a, b) in enumerate(pairwise(points)):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"{prefix}route_{i}",
                    type="capsule",
                    size="0.10",
                    fromto=f"{a.x} {a.y} 0.1 {b.x} {b.y} 0.1",
                    rgba=color,
                    contype="0",
                    conaffinity="0",
                )
        self.xml = ET.tostring(scene, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self._rigs = {
            door: MujocoSimulator._attach(
                self.model,
                self.data,
                self._prefix(door),
                self.vehicle,
                first.obstacles,
                self.xml,
            )
            for door in doors
        }
        self._chassis = {
            self.model.geom(self._prefix(door) + name).id: door
            for door in doors
            for name in (TRACTOR_COLLISION_GEOM, TRAILER_COLLISION_GEOM)
        }
        self._fixed = next(iter(self._rigs.values()))._wall_geoms
        self.reset()

    @staticmethod
    def _prefix(door: int) -> str:
        return f"rig_{door:02d}_"

    def _route_in_world(self, task: CampusDockingEnv) -> tuple[Point2D, ...]:
        return tuple(
            self.world.to_dock(task.campus.to_site(p)) for p in task.path.points
        )

    def reset(self, *, seed: int | None = None) -> dict[int, FloatArray]:
        mujoco.mj_resetData(self.model, self.data)
        self.observations: dict[int, FloatArray] = {}
        self.outcomes: dict[int, str] = {}
        self.collisions: set[tuple[int, int | None]] = set()
        for door, task in self.tasks.items():
            task.simulator = self._kinematic[door]
            self.observations[door], _ = task.reset(seed=seed)
            state = self._initial_states[door]
            point = self.world.to_dock(task.campus.to_site(state.tractor_pose.position))
            rotation = task.campus.frame_yaw - self.world.frame_yaw
            self._rigs[door]._place(
                Pose2D(point.x, point.y, wrap_angle(state.tractor_pose.yaw + rotation)),
                wrap_angle(state.trailer_pose.yaw + rotation),
                state.steering_angle,
            )
            task.simulator = _DoorFramePlant(self._rigs[door], self.world, task.campus)
        mujoco.mj_forward(self.model, self.data)
        footprints = {}
        for door, rig in self._rigs.items():
            state = rig.state
            footprints[door] = (
                self.vehicle.tractor.footprint(state.tractor_pose),
                self.vehicle.trailer.footprint(state.trailer_pose),
            )
        for a, b in combinations(footprints, 2):
            if any(
                polygons_intersect(p, q) for p in footprints[a] for q in footprints[b]
            ):
                raise ValueError(f"rigs at doors {a} and {b} overlap at reset")
        self._record_contacts()
        if self.collisions:
            raise ValueError(
                f"rigs have collision contacts at reset: {self.collisions}"
            )
        return dict(self.observations)

    @property
    def finished(self) -> bool:
        return len(self.outcomes) == len(self.tasks) or any(
            outcome != "success" for outcome in self.outcomes.values()
        )

    def controller_context(self, door: int) -> ControllerContext:
        task = self.tasks[door]
        return ControllerContext(
            self.observations[door],
            task.state,
            task.path,
            task.tracking,
            task.vehicle,
            task.episode_steps,
        )

    def _record_contacts(self) -> None:
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = contact.geom1, contact.geom2
            first, second = self._chassis.get(a), self._chassis.get(b)
            if first is not None and second is not None and first != second:
                self.collisions.add((min(first, second), max(first, second)))
            if first is not None and b in self._fixed:
                self.collisions.add((first, None))
            if second is not None and a in self._fixed:
                self.collisions.add((second, None))

    def step(self, actions: Mapping[int, ActionArray]) -> dict[int, FloatArray]:
        if self.finished:
            raise RuntimeError("fleet episode ended; call reset()")
        if actions.keys() != self.tasks.keys() - self.outcomes.keys():
            raise ValueError(
                "provide one action for each unfinished rig, keyed by door"
            )
        candidates = {
            door: self.tasks[door]._validate_action(action)
            for door, action in actions.items()
        }
        commands = {
            door: self.tasks[door]._command(action)
            for door, action in candidates.items()
        }
        steering = {door: rig.steering_target for door, rig in self._rigs.items()}
        brake = VehicleCommand(0.0, 0.0)
        for _ in range(self.vehicle.timing.mujoco_substeps_per_control):
            for door, rig in self._rigs.items():
                rig._advance_controls(commands.get(door, brake))
            mujoco.mj_step(self.model, self.data)
            self._record_contacts()
        mujoco.mj_forward(self.model, self.data)
        self._record_contacts()
        for door, rig in self._rigs.items():
            rig._finish_control_period(steering[door])
        for door, command in commands.items():
            task = self.tasks[door]
            observation, _, terminated, truncated, info = task._finish_step(
                task.state, command
            )
            self.observations[door] = observation
            if terminated or truncated:
                self.outcomes[door] = info["termination_reason"]
        for a, b in self.collisions:
            self.outcomes[a] = "collision"
            if b is not None:
                self.outcomes[b] = "collision"
        return dict(self.observations)
