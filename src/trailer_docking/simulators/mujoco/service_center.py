"""Configurable full-size cross-dock yard in the assigned door's local frame."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, cos, radians, sin
from pathlib import Path
from typing import Self
from xml.etree import ElementTree as ET

import yaml

from trailer_docking.core.config import DockConfiguration, VehicleConfiguration
from trailer_docking.core.obstacles import Obstacle, obstacle_name
from trailer_docking.simulators.mujoco.builder import DOCK_WALL_GEOMS

Vector3 = tuple[float, float, float]
CameraSpec = tuple[Vector3, float, float, float]


@dataclass(frozen=True)
class ServiceCenter:
    specification_id: str
    yard_width: float
    yard_depth: float
    terminal_length: float
    terminal_depth: float
    terminal_height: float
    doors: int
    door_pitch: float
    door_width: float
    door_height: float
    platform_height: float
    target_door: int
    occupied_doors: tuple[int, ...]
    apron_depth: float
    gate_center: float
    gate_width: float
    fence_height: float
    staging: tuple[tuple[float, float], ...]
    demo_start: tuple[float, float, float, float]
    palette: dict[str, str]

    @classmethod
    def load(cls, path: Path, door: int | None = None) -> Self:
        data = yaml.safe_load(path.read_text())
        data["occupied_doors"] = tuple(data["occupied_doors"])
        data["staging"] = tuple(tuple(position) for position in data["staging"])
        data["demo_start"] = tuple(data["demo_start"])
        yard = cls(**data)
        return replace(yard, target_door=door) if door is not None else yard

    def __post_init__(self) -> None:
        ids = range(1, self.doors + 1)
        if self.target_door not in ids or self.target_door in self.occupied_doors:
            raise ValueError("select a free numbered dock door")
        if len(set(self.occupied_doors)) != len(self.occupied_doors) or any(
            door not in ids for door in self.occupied_doors
        ):
            raise ValueError("occupied door numbers must be distinct and in range")
        if not (
            0 < self.door_width < self.door_pitch
            and (self.doors_per_face - 1) * self.door_pitch + self.door_width
            < self.terminal_length
            and self.terminal_length < self.yard_width
            and 0 < self.apron_depth < self.yard_depth
            and abs(self.gate_center) + self.gate_width / 2 < self.yard_width / 2
        ):
            raise ValueError("service center dimensions leave insufficient clearance")

    @property
    def doors_per_face(self) -> int:
        return self.doors

    @property
    def center(self) -> float:
        return ((self.doors + 1) / 2 - self.target_door) * self.door_pitch

    def door_y(self, door: int) -> float:
        return (door - self.target_door) * self.door_pitch

    def manifest(
        self, dock: DockConfiguration
    ) -> list[dict[str, str | bool | float | list[float]]]:
        geometry = dock.geometry
        return [
            {
                "id": f"{door:02d}",
                "availability": (
                    "assigned"
                    if door == self.target_door
                    else "occupied"
                    if door in self.occupied_doors
                    else "free"
                ),
                "occupied": door in self.occupied_doors,
                "center_m": [0.0, self.door_y(door)],
                "approach_heading_rad": geometry.target_trailer_yaw,
                "goal_pose": [
                    geometry.target_position.x,
                    self.door_y(door) + geometry.target_position.y,
                    geometry.target_trailer_yaw,
                ],
                "opening_width_height_m": [self.door_width, self.door_height],
                "scoring_envelope_width_depth_m": [
                    geometry.interior_width,
                    geometry.interior_depth,
                ],
                "tolerances_m_rad": [
                    geometry.longitudinal_tolerance,
                    geometry.lateral_tolerance,
                    geometry.trailer_yaw_tolerance,
                ],
            }
            for door in range(1, self.doors + 1)
        ]

    def fences(self) -> tuple[Obstacle, ...]:
        """Rectangular perimeter segments; the entrance has an explicit gap."""
        half = self.yard_width / 2
        low, high = self.center - half, self.center + half
        gate = self.center + self.gate_center
        height = self.fence_height
        back, front = -self.terminal_depth - 5, self.yard_depth
        return (
            Obstacle((front + back) / 2, low, front - back, 0.28, height=height),
            Obstacle((front + back) / 2, high, front - back, 0.28, height=height),
            Obstacle(back, self.center, 0.28, self.yard_width, height=height),
            Obstacle(
                front,
                (low + gate - self.gate_width / 2) / 2,
                0.28,
                gate - self.gate_width / 2 - low,
                height=height,
            ),
            Obstacle(
                front,
                (high + gate + self.gate_width / 2) / 2,
                0.28,
                high - gate - self.gate_width / 2,
                height=height,
            ),
        )

    def parked(
        self, vehicle: VehicleConfiguration, dock: DockConfiguration
    ) -> tuple[Obstacle, ...]:
        trailer = vehicle.trailer
        length = trailer.footprint_x.span
        width = trailer.body_width
        height = trailer.body_height + trailer.body_bottom_height
        rear = dock.geometry.target_position.x
        return tuple(
            Obstacle(x, y, length, width, height=height)
            for x, y in (
                *(
                    (rear + length / 2, self.door_y(door))
                    for door in self.occupied_doors
                ),
                *((x, self.center + y) for x, y in self.staging),
            )
        )

    def obstacles(
        self,
        vehicle: VehicleConfiguration,
        dock: DockConfiguration,
        *,
        parked_collisions: bool = True,
    ) -> tuple[Obstacle, ...]:
        parked = self.parked(vehicle, dock) if parked_collisions else ()
        buildings = (
            Obstacle(
                -self.terminal_depth / 2,
                self.center,
                self.terminal_depth,
                self.terminal_length,
                height=self.terminal_height,
            ),
            *(
                Obstacle(x, y, length, width, height=3.24)
                for _, x, y, length, width in self.offices()
            ),
        )
        poles = tuple(
            Obstacle(x, y, 0.19, 0.19, height=9.2) for x, y in self.light_poles()
        )
        return self.fences() + buildings + poles + parked

    def offices(self) -> tuple[tuple[str, float, float, float, float], ...]:
        center = self.center
        return (
            ("dispatch", -5, center - self.terminal_length / 2 - 7, 9.5, 12),
            (
                "gate",
                self.yard_depth + 1.8,
                center + self.gate_center - self.gate_width / 2 - 3,
                4,
                4.1,
            ),
            ("service", 75, center - self.yard_width / 2 + 2.6, 13, 5.1),
        )

    def light_poles(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            (x, self.center + y)
            for x, y in ((24, -44), (24, 44), (77, -70), (77, 70), (96, 16))
        )

    def cameras(self) -> dict[str, CameraSpec]:
        return {
            "terminal_aerial": ((45, self.center - 4, 0.8), 240, 131, -56),
            "dock_approach": ((24, 4, 1.5), 70, 142, -41),
            "terminal_overhead": ((37, self.center, 0), 173, 90, -89.5),
            "door_side": ((8, 0, 1.65), 36, 153, -30),
        }


def _vec(*values: float) -> str:
    return " ".join(f"{value:.6g}" for value in values)


def _box(
    world: ET.Element,
    name: str,
    center: Vector3,
    size: Vector3,
    color: str,
    **extra: str,
) -> None:
    ET.SubElement(
        world,
        "geom",
        extra,
        name=name,
        type="box",
        pos=_vec(*center),
        size=_vec(*(value / 2 for value in size)),
        rgba=color,
        contype="0",
        conaffinity="0",
    )


def _sign(
    world: ET.Element,
    name: str,
    text: str,
    x: float,
    y: float,
    z: float,
    height: float,
    color: str,
    *,
    face_up: bool = False,
) -> None:
    """Render a small stencil in geometry with a compact 3x5 bitmap font."""
    font = {
        "0": ("111", "101", "101", "101", "111"),
        "1": ("010", "110", "010", "010", "111"),
        "2": ("111", "001", "111", "100", "111"),
        "3": ("111", "001", "111", "001", "111"),
        "4": ("101", "101", "111", "001", "001"),
        "5": ("111", "100", "111", "001", "111"),
        "6": ("111", "100", "111", "101", "111"),
        "7": ("111", "001", "010", "010", "010"),
        "8": ("111", "101", "111", "101", "111"),
        "9": ("111", "101", "111", "001", "111"),
        "A": ("010", "101", "111", "101", "101"),
        "C": ("111", "100", "100", "100", "111"),
        "D": ("110", "101", "101", "101", "110"),
        "E": ("111", "100", "110", "100", "111"),
        "F": ("111", "100", "110", "100", "100"),
        "G": ("111", "100", "101", "101", "111"),
        "H": ("101", "101", "111", "101", "101"),
        "I": ("111", "010", "010", "010", "111"),
        "L": ("100", "100", "100", "100", "111"),
        "N": ("101", "111", "111", "111", "101"),
        "O": ("111", "101", "101", "101", "111"),
        "P": ("111", "101", "111", "100", "100"),
        "R": ("110", "101", "110", "101", "101"),
        "S": ("111", "100", "111", "001", "111"),
        "T": ("111", "010", "010", "010", "010"),
        "V": ("101", "101", "101", "101", "010"),
        "Y": ("101", "101", "010", "010", "010"),
        " ": ("000",) * 5,
    }
    unit = height / 5
    for letter, symbol in enumerate(text):
        for row, pixels in enumerate(font[symbol]):
            for col, lit in enumerate(pixels):
                if lit == "0":
                    continue
                horizontal = (4 * letter + col - (4 * len(text) - 2) / 2) * unit
                vertical = (2 - row) * unit
                pos = (
                    (x - vertical, y + horizontal, z)
                    if face_up
                    else (x, y + horizontal, z + vertical)
                )
                size = (unit, unit, 0.008) if face_up else (0.018, unit, unit)
                _box(world, f"{name}_{letter}_{row}_{col}", pos, size, color)


def _door(
    world: ET.Element,
    yard: ServiceCenter,
    door: int,
    *,
    y: float | None = None,
    active: bool | None = None,
) -> None:
    y = yard.door_y(door) if y is None else y
    prefix = f"door_{door:02d}"
    p = yard.palette
    active = door == yard.target_door if active is None else active
    w, h, z = yard.door_width, yard.door_height, yard.platform_height
    dark = "0.072 0.085 0.09 1"
    _box(
        world, prefix + "_seal", (0.047, y, z + h / 2), (0.21, w + 0.45, h + 0.4), dark
    )
    _box(
        world,
        prefix + "_shutter",
        (0.165, y, z + h / 2),
        (0.04, w, h),
        "0.31 0.37 0.40 1" if door not in yard.occupied_doors else dark,
    )
    for slat in range(1, 9):
        _box(
            world,
            f"{prefix}_slat_{slat}",
            (0.19, y, z + h * slat / 9),
            (0.025, w - 0.06, 0.024),
            "0.20 0.25 0.28 1",
        )
    for side in (-1, 1):
        edge = y + side * (w / 2 + 0.19)
        _box(
            world,
            f"{prefix}_bumper_{side}",
            (0.26, edge, z - 0.10),
            (0.35, 0.24, 0.38),
            dark,
        )
        # Bollards sit flush against the facade, outside the drivable envelope.
        _box(
            world,
            f"{prefix}_bollard_{side}",
            (0.09, y + side * 1.94, 0.47),
            (0.22, 0.18, 0.94),
            p["yellow"],
        )
    _box(
        world, prefix + "_lip", (0.27, y, z - 0.025), (0.42, w * 0.8, 0.055), p["trim"]
    )
    _box(
        world, prefix + "_sign", (0.08, y, z + h + 0.52), (0.17, 1.08, 0.59), p["trim"]
    )
    _sign(
        world, prefix + "_id", f"{door:02d}", 0.177, y, z + h + 0.52, 0.38, p["white"]
    )
    status = (
        p["green"]
        if active
        else "0.70 0.15 0.10 1"
        if door in yard.occupied_doors
        else "0.24 0.27 0.27 1"
    )
    _box(
        world,
        prefix + "_light",
        (0.22, y + 1.65, z + h + 0.24),
        (0.24, 0.23, 0.22),
        status,
    )
    _sign(
        world,
        prefix + "_ground",
        f"{door:02d}",
        18.8,
        y,
        0.027,
        0.77,
        p["green"] if active else p["white"],
        face_up=True,
    )
    for side in (-1, 1):
        _box(
            world,
            f"{prefix}_stripe_{side}",
            (9.3, y + side * 1.78, 0.018),
            (17.2, 0.09, 0.01),
            p["green"] if active else p["yellow"],
        )


def _parked_trailer(
    world: ET.Element, obstacle: Obstacle, vehicle: VehicleConfiguration, number: int
) -> None:
    x, y, length, width = obstacle.x, obstacle.y, obstacle.length, obstacle.width
    body = vehicle.trailer
    bottom, height = body.body_bottom_height, body.body_height
    rear = x - length / 2
    rubber = "0.071 0.078 0.083 1"
    steel = "0.23 0.25 0.26 1"
    prefix = f"parked_{number:02d}"
    colors = ("0.77 0.79 0.78 1", "0.63 0.70 0.73 1", "0.86 0.83 0.75 1")
    _box(
        world,
        prefix + "_van",
        (x, y, bottom + height / 2),
        (length, width, height),
        colors[number % len(colors)],
    )
    _box(
        world,
        prefix + "_chassis",
        (x, y, bottom - 0.08),
        (length - 0.12, width - 0.18, 0.22),
        steel,
    )
    _box(
        world,
        prefix + "_door_pair",
        (rear - 0.018, y, bottom + height / 2),
        (0.035, width - 0.13, height - 0.17),
        "0.55 0.61 0.62 1",
    )
    for side in (-1, 1):
        lateral = y + side * (width / 2 - 0.12)
        _box(
            world,
            f"{prefix}_lock_{side}",
            (rear - 0.049, y + side * 0.62, bottom + height / 2),
            (0.033, 0.045, height - 0.24),
            steel,
        )
        _box(
            world,
            f"{prefix}_light_{side}",
            (rear - 0.08, lateral, bottom - 0.07),
            (0.04, 0.17, 0.11),
            "0.73 0.12 0.09 1",
        )
        _box(
            world,
            f"{prefix}_leg_{side}",
            (x + length * 0.29, y + side * 0.80, bottom / 2),
            (0.16, 0.15, bottom),
            steel,
        )
        _box(
            world,
            f"{prefix}_foot_{side}",
            (x + length * 0.29, y + side * 0.80, 0.045),
            (0.30, 0.26, 0.09),
            steel,
        )
        _box(
            world,
            f"{prefix}_reflector_{side}",
            (x, y + side * width / 2, bottom + 0.08),
            (length - 0.60, 0.022, 0.042),
            "0.72 0.17 0.13 1",
        )
        for axle_index, offset in enumerate((-0.58, 0.58)):
            axle = rear + body.rear_overhang + offset
            for suffix, radius, depth, color in (
                ("tire", vehicle.wheels.radius, 0.19, rubber),
                ("hub", 0.21, 0.207, "0.46 0.49 0.50 1"),
            ):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"{prefix}_{side}_{axle_index}_{suffix}",
                    type="cylinder",
                    pos=_vec(
                        axle, y + side * (width / 2 - 0.19), vehicle.wheels.radius
                    ),
                    size=_vec(radius, depth),
                    zaxis="0 1 0",
                    rgba=color,
                    contype="0",
                    conaffinity="0",
                )


def _buildings(
    world: ET.Element, yard: ServiceCenter, *, center: float | None = None
) -> None:
    p, c = yard.palette, yard.center if center is None else center
    depth, length, height = (
        yard.terminal_depth,
        yard.terminal_length,
        yard.terminal_height,
    )
    _box(
        world,
        "terminal_shell",
        (-depth / 2, c, height / 2),
        (depth, length, height),
        p["wall"],
    )
    _box(
        world,
        "terminal_base",
        (-0.06, c, yard.platform_height / 2),
        (0.22, length, yard.platform_height),
        "0.34 0.37 0.37 1",
    )
    _box(
        world,
        "terminal_roof",
        (-depth / 2, c, height + 0.13),
        (depth + 0.5, length + 0.44, 0.26),
        p["roof"],
    )
    _box(
        world,
        "terminal_fascia",
        (0.02, c, height - 0.28),
        (0.38, length + 0.25, 0.62),
        p["trim"],
    )
    _sign(
        world,
        "terminal_name",
        "FREIGHT SERVICE CENTER",
        0.23,
        c,
        height - 0.27,
        0.34,
        p["white"],
    )
    for index in range(ceil(length / 1.35)):
        y = c - length / 2 + 0.2 + index * 1.35
        _box(
            world,
            f"facade_rib_{index}",
            (0.012, y, 3.25),
            (0.065, 0.046, 4.25),
            "0.37 0.44 0.49 1",
        )
    for index, y in enumerate((c - 19, c - 7, c + 7, c + 19)):
        _box(
            world,
            f"roof_monitor_{index}",
            (-depth / 2, y, height + 0.48),
            (4.7, 1.7, 0.48),
            p["trim"],
        )
        _box(
            world,
            f"roof_monitor_glass_{index}",
            (-depth / 2, y, height + 0.733),
            (4.35, 1.41, 0.033),
            "0.34 0.56 0.63 1",
        )
    for ident, x, y, length, width in yard.offices():
        _box(world, ident + "_office", (x, y, 1.62), (length, width, 3.24), p["wall"])
        _box(
            world,
            ident + "_roof",
            (x, y, 3.35),
            (length + 0.42, width + 0.42, 0.24),
            p["trim"],
        )
        _box(
            world,
            ident + "_window",
            (x + length / 2 + 0.012, y - 0.43, 2),
            (0.035, max(1.5, width - 3), 0.93),
            "0.12 0.29 0.37 1",
        )
        _box(
            world,
            ident + "_door",
            (x + length / 2 + 0.022, y + width / 2 - 0.76, 1.01),
            (0.044, 0.93, 2.02),
            p["trim"],
        )
        _sign(
            world,
            ident + "_label",
            {"dispatch": "OFFICE", "gate": "GATE", "service": "SERVICE"}[ident],
            x + length / 2 + 0.049,
            y,
            2.83,
            0.29,
            p["white"],
        )


def _yard(world: ET.Element, yard: ServiceCenter) -> None:
    p, c = yard.palette, yard.center
    back = -yard.terminal_depth - 5
    _box(
        world,
        "yard_asphalt",
        ((yard.yard_depth + back) / 2, c, 0.001),
        (yard.yard_depth - back, yard.yard_width, 0.003),
        p["asphalt"],
    )
    _box(
        world,
        "concrete_apron",
        (yard.apron_depth / 2, c, 0.007),
        (yard.apron_depth, yard.terminal_length + 10, 0.009),
        p["concrete"],
    )
    join_color = "0.37 0.40 0.41 1"
    for seam_x in range(6, int(yard.apron_depth), 6):
        _box(
            world,
            f"apron_joint_{seam_x}",
            (seam_x, c, 0.013),
            (0.025, yard.terminal_length + 10, 0.003),
            join_color,
        )
    for side in (-1, 1):
        _box(
            world,
            f"yard_lane_{side}",
            (yard.apron_depth + 5 + side * 4, c, 0.017),
            (0.10, yard.yard_width - 12, 0.01),
            p["white"],
        )
    for i, lane_y in enumerate(range(-69, 72, 9)):
        _box(
            world,
            f"traffic_dash_{i}",
            (yard.apron_depth + 5, c + lane_y, 0.018),
            (0.15, 3.5, 0.01),
            p["yellow"],
        )
    for index, (x, y) in enumerate(yard.staging):
        for side in (-1, 1):
            _box(
                world,
                f"staging_line_{index}_{side}",
                (x, c + y + side * 2.05, 0.016),
                (16, 0.10, 0.007),
                p["white"],
            )
    entrance = c + yard.gate_center
    _box(
        world,
        "access_road",
        (yard.yard_depth + 11, entrance, 0.001),
        (22, yard.gate_width, 0.003),
        p["asphalt"],
    )
    _box(
        world, "entry_arrow_stem", (81, entrance, 0.018), (3.0, 0.22, 0.009), p["white"]
    )
    for side in (-1, 1):
        _box(
            world,
            f"entry_arrow_tip_{side}",
            (79.65, entrance + side * 0.41, 0.018),
            (1.45, 0.22, 0.009),
            p["white"],
            euler=_vec(0, 0, side * 0.66),
        )
        _box(
            world,
            f"entry_lane_edge_{side}",
            (
                yard.yard_depth + 11,
                entrance + side * (yard.gate_width / 2 - 0.35),
                0.018,
            ),
            (22, 0.085, 0.009),
            p["white"],
        )
    for i in range(9):
        _box(
            world,
            f"entry_crosswalk_{i}",
            (88, entrance + (i - 4) * 0.95, 0.018),
            (2.3, 0.34, 0.009),
            p["white"],
        )
    _sign(
        world, "speed_marking", "10", 94, entrance, 0.025, 2.1, p["white"], face_up=True
    )
    for side in (-1, 1):
        _box(
            world,
            f"entry_post_{side}",
            (yard.yard_depth, entrance + side * yard.gate_width / 2, 1.3),
            (0.32, 0.32, 2.6),
            p["yellow"],
        )
    for i, obstacle in enumerate(yard.fences()):
        along_x = obstacle.length > obstacle.width
        span = obstacle.length if along_x else obstacle.width
        segments = ceil(span / 4)
        for k in range(segments + 1):
            offset = span * (k / segments - 0.5)
            x = obstacle.x + (offset if along_x else 0.0)
            y = obstacle.y + (0.0 if along_x else offset)
            _box(
                world,
                f"fence_{i}_post_{k}",
                (x, y, 1.22),
                (0.10, 0.10, 2.44),
                p["trim"],
            )
        for k, z in enumerate((0.36, 1.02, 1.68, 2.30)):
            _box(
                world,
                f"fence_{i}_rail_{k}",
                (obstacle.x, obstacle.y, z),
                (span, 0.055, 0.048) if along_x else (0.055, span, 0.048),
                "0.30 0.35 0.37 1",
            )
    for i, (x, y) in enumerate(yard.light_poles()):
        _box(world, f"light_pole_{i}", (x, y, 4.6), (0.19, 0.19, 9.2), p["trim"])
        _box(world, f"luminaire_{i}", (x, y, 9.2), (1.4, 0.45, 0.15), p["white"])


def _hide_replaced_dock_and_obstacles(world: ET.Element, count: int) -> None:
    names = (*DOCK_WALL_GEOMS, *(obstacle_name(index) for index in range(count)))
    for name in names:
        # A native viewer shortcut can make collision group 3 visible. The
        # collision boxes share faces with the detailed campus meshes.
        for geom_name in (name, f"{name}_visual"):
            geom = world.find(f"geom[@name='{geom_name}']")
            if geom is not None:
                geom.set("rgba", "0 0 0 0")


def style_service_center(
    scene: ET.Element,
    yard: ServiceCenter,
    vehicle: VehicleConfiguration,
    dock: DockConfiguration,
    parked_collisions: bool,
) -> None:
    """Dress an existing MJCF scene without altering its collision contract."""
    world = scene.find("worldbody")
    asset = scene.find("asset")
    assert world is not None and asset is not None
    ground = world.find("geom[@name='ground']")
    assert ground is not None
    ground.attrib.pop("material", None)
    ground.set("rgba", "0.38 0.43 0.38 1")
    floor = world.find("site[@name='dock_bay_floor']")
    assert floor is not None
    floor.set("rgba", "0 0 0 0")
    count = len(yard.obstacles(vehicle, dock, parked_collisions=parked_collisions))
    _hide_replaced_dock_and_obstacles(world, count)
    _buildings(world, yard)
    _yard(world, yard)
    for door in range(1, yard.doors + 1):
        _door(world, yard, door)
    for index, obstacle in enumerate(yard.parked(vehicle, dock), 1):
        _parked_trailer(world, obstacle, vehicle, index)
    for name, (target, distance, azimuth, elevation) in yard.cameras().items():
        a, e = radians(azimuth), radians(elevation)
        forward = (cos(a) * cos(e), sin(a) * cos(e), sin(e))
        position = tuple(
            t - distance * axis for t, axis in zip(target, forward, strict=True)
        )
        axes = (sin(a), -cos(a), 0.0, -cos(a) * sin(e), -sin(a) * sin(e), cos(e))
        ET.SubElement(
            world, "camera", name=name, pos=_vec(*position), xyaxes=_vec(*axes)
        )
    # A neutral sky remains visible on low cameras.
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width="128",
        height="128",
        rgb1=".43 .62 .76",
        rgb2=".80 .85 .88",
    )
