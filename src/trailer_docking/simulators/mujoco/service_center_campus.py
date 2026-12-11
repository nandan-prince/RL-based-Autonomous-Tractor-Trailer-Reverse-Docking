"""Two-sided, 40-door cross-dock campus built on the service-center model."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, pi, radians
from xml.etree import ElementTree as ET

from trailer_docking.core.config import DockConfiguration, VehicleConfiguration
from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import Point2D, wrap_angle
from trailer_docking.simulators.mujoco.service_center import (
    CameraSpec,
    ServiceCenter,
    _box,
    _buildings,
    _door,
    _hide_replaced_dock_and_obstacles,
    _parked_trailer,
    _sign,
    _vec,
)


@dataclass(frozen=True)
class CampusServiceCenter(ServiceCenter):
    staging_rows: tuple[tuple[float, float, int, float, float, float], ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.doors % 2:
            raise ValueError("the cross-dock needs equally sized door banks")
        object.__setattr__(
            self, "staging_rows", tuple(tuple(row) for row in self.staging_rows)
        )

    @property
    def doors_per_face(self) -> int:
        return self.doors // 2

    def door_frame(self, door: int) -> tuple[float, float, int]:
        """Site x, site y, and sign of the dock-local axes."""
        count = self.doors_per_face
        side = 1 if door <= count else -1
        index = (door - 1) % count
        return (
            0.0 if side == 1 else -self.terminal_depth,
            side * (index - (count - 1) / 2) * self.door_pitch,
            side,
        )

    def to_site(self, point: Point2D) -> Point2D:
        x, y, side = self.door_frame(self.target_door)
        return Point2D(x + side * point.x, y + side * point.y)

    def to_dock(self, point: Point2D) -> Point2D:
        x, y, side = self.door_frame(self.target_door)
        return Point2D(side * (point.x - x), side * (point.y - y))

    def bounds(self) -> tuple[Bounds1D, Bounds1D]:
        half = self.yard_width / 2
        low = self.to_dock(Point2D(-self.yard_depth - self.terminal_depth, -half))
        high = self.to_dock(Point2D(self.yard_depth, half))
        return (
            Bounds1D(min(low.x, high.x), max(low.x, high.x)),
            Bounds1D(min(low.y, high.y), max(low.y, high.y)),
        )

    @property
    def frame_yaw(self) -> float:
        return 0.0 if self.target_door <= self.doors_per_face else pi

    @property
    def center(self) -> float:
        return self.to_dock(Point2D(0, 0)).y

    def door_y(self, door: int) -> float:
        x, y, _ = self.door_frame(door)
        return self.to_dock(Point2D(x, y)).y

    def manifest(
        self, dock: DockConfiguration
    ) -> list[dict[str, str | bool | float | list[float]]]:
        doors = super().manifest(dock)
        geometry = dock.geometry
        for number, entry in enumerate(doors, 1):
            x, y, side = self.door_frame(number)
            heading = 0.0 if side == 1 else pi
            entry["center_m"] = [x, y]
            entry["approach_heading_rad"] = heading
            entry["goal_pose"] = [
                x + side * geometry.target_position.x,
                y + side * geometry.target_position.y,
                heading,
            ]
        return doors

    def offices(self) -> tuple[tuple[str, float, float, float, float], ...]:
        return (
            ("dispatch", -15, -57, 33, 12),
            ("gate", self.yard_depth - 3, self.gate_center - 11, 5, 4.2),
            ("service", -17, 123, 48, 23),
        )

    def site_fences(self) -> tuple[Obstacle, ...]:
        front, back = self.yard_depth, -self.yard_depth - self.terminal_depth
        low, high = -self.yard_width / 2, self.yard_width / 2
        gate_low = self.gate_center - self.gate_width / 2
        gate_high = self.gate_center + self.gate_width / 2
        return (
            Obstacle(
                (front + back) / 2, low, front - back, 0.28, height=self.fence_height
            ),
            Obstacle(
                (front + back) / 2, high, front - back, 0.28, height=self.fence_height
            ),
            Obstacle(back, 0, 0.28, self.yard_width, height=self.fence_height),
            Obstacle(
                front,
                (low + gate_low) / 2,
                0.28,
                gate_low - low,
                height=self.fence_height,
            ),
            Obstacle(
                front,
                (high + gate_high) / 2,
                0.28,
                high - gate_high,
                height=self.fence_height,
            ),
        )

    def _dock_obstacle(self, obstacle: Obstacle) -> Obstacle:
        point = self.to_dock(Point2D(obstacle.x, obstacle.y))
        return Obstacle(
            point.x,
            point.y,
            obstacle.length,
            obstacle.width,
            wrap_angle(obstacle.yaw - self.frame_yaw),
            obstacle.height,
        )

    def reframe_obstacle(
        self, obstacle: Obstacle, source: CampusServiceCenter
    ) -> Obstacle:
        point = source.to_site(Point2D(obstacle.x, obstacle.y))
        return self._dock_obstacle(
            Obstacle(
                point.x,
                point.y,
                obstacle.length,
                obstacle.width,
                wrap_angle(obstacle.yaw + source.frame_yaw),
                obstacle.height,
            )
        )

    def fences(self) -> tuple[Obstacle, ...]:
        return tuple(self._dock_obstacle(box) for box in self.site_fences())

    def site_parked(
        self, vehicle: VehicleConfiguration, dock: DockConfiguration
    ) -> tuple[Obstacle, ...]:
        trailer = vehicle.trailer
        length, width = trailer.footprint_x.span, trailer.body_width
        height = trailer.body_height + trailer.body_bottom_height
        offset = dock.geometry.target_position.x + length / 2
        occupied = []
        for door in self.occupied_doors:
            x, y, side = self.door_frame(door)
            occupied.append(
                Obstacle(
                    x + side * offset, y, length, width, 0 if side == 1 else pi, height
                )
            )
        for x, y, count, dx, dy, yaw in self.staging_rows:
            occupied.extend(
                Obstacle(x + i * dx, y + i * dy, length, width, radians(yaw), height)
                for i in range(count)
            )
        return tuple(occupied)

    def parked(
        self, vehicle: VehicleConfiguration, dock: DockConfiguration
    ) -> tuple[Obstacle, ...]:
        return tuple(
            self._dock_obstacle(box) for box in self.site_parked(vehicle, dock)
        )

    def obstacles(
        self,
        vehicle: VehicleConfiguration,
        dock: DockConfiguration,
        *,
        parked_collisions: bool = True,
    ) -> tuple[Obstacle, ...]:
        buildings = (
            Obstacle(
                -self.terminal_depth / 2,
                0,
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
            Obstacle(x, y, 0.22, 0.22, height=10.0) for x, y in self.light_poles()
        )
        static = self.fences() + tuple(
            self._dock_obstacle(box) for box in buildings + poles
        )
        return static + self.parked(vehicle, dock) if parked_collisions else static

    def light_poles(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            (x, y)
            for x in (63.0, -self.terminal_depth - 63)
            for y in (-87.0, -47.0, 66.0, 100.0, 146.0)
        )

    def cameras(self) -> dict[str, CameraSpec]:
        center = self.to_dock(Point2D(-self.terminal_depth / 2, 0))
        south = self.frame_yaw != 0.0
        return {
            "terminal_aerial": (
                (center.x, center.y, 0.8),
                490,
                311 if south else 131,
                -58,
            ),
            "dock_approach": ((28, 4, 1.5), 75, 142, -41),
            "terminal_overhead": (
                (center.x, center.y, 0),
                305,
                0 if south else 180,
                -89.5,
            ),
            "door_side": ((8, 0, 1.65), 36, 153, -30),
        }


def _campus_paving(site: ET.Element, yard: CampusServiceCenter) -> None:
    p = yard.palette
    front, back = yard.yard_depth, -yard.yard_depth - yard.terminal_depth
    _box(
        site,
        "campus_asphalt",
        ((front + back) / 2, 0, 0.002),
        (front - back, yard.yard_width, 0.004),
        p["asphalt"],
    )
    _box(
        site,
        "campus_access_road",
        (front + 11, yard.gate_center, 0.002),
        (22, yard.gate_width, 0.004),
        p["asphalt"],
    )
    for face, edge, side in (("east", 0, 1), ("west", -yard.terminal_depth, -1)):
        _box(
            site,
            f"{face}_concrete",
            (edge + side * yard.apron_depth / 2, 0, 0.008),
            (yard.apron_depth, yard.terminal_length + 13, 0.008),
            p["concrete"],
        )
        for seam in range(8, int(yard.apron_depth), 8):
            _box(
                site,
                f"{face}_seam_{seam}",
                (edge + side * seam, 0, 0.014),
                (0.028, yard.terminal_length + 13, 0.003),
                "0.39 0.42 0.43 1",
            )
        for lane_y in range(-145, 146, 9):
            _box(
                site,
                f"{face}_lane_{lane_y}",
                (edge + side * 61, lane_y, 0.018),
                (0.10, 3.7, 0.006),
                p["yellow"],
            )
    for row, (x, y, count, dx, dy, _) in enumerate(yard.staging_rows):
        for i in range(count + 1):
            _box(
                site,
                f"staging_{row}_stripe_{i}",
                (x + (i - 0.5) * dx, y + (i - 0.5) * dy, 0.016),
                (16, 0.10, 0.007),
                p["white"],
            )
    for index in range(9):
        _box(
            site,
            f"gate_crossing_{index}",
            (front - 7, yard.gate_center + (index - 4) * 1.1, 0.025),
            (2.7, 0.37, 0.008),
            p["white"],
        )
    _sign(
        site,
        "campus_speed",
        "10",
        front - 2,
        yard.gate_center,
        0.028,
        2.2,
        p["white"],
        face_up=True,
    )
    for index, fence in enumerate(yard.site_fences()):
        along_x = fence.length > fence.width
        span = fence.length if along_x else fence.width
        size = (span, 0.07, 0.055) if along_x else (0.07, span, 0.055)
        for rail, z in enumerate((0.43, 1.15, 1.83, 2.36)):
            _box(
                site,
                f"campus_fence_{index}_rail_{rail}",
                (fence.x, fence.y, z),
                size,
                p["trim"],
            )
        segments = ceil(span / 4)
        for number in range(segments + 1):
            offset = span * (number / segments - 0.5)
            x, y = (
                (fence.x + offset, fence.y) if along_x else (fence.x, fence.y + offset)
            )
            _box(
                site,
                f"campus_fence_{index}_post_{number}",
                (x, y, 1.2),
                (0.11, 0.11, 2.4),
                p["trim"],
            )
    for index, (x, y) in enumerate(yard.light_poles()):
        _box(site, f"campus_pole_{index}", (x, y, 4.9), (0.22, 0.22, 9.8), p["trim"])
        _box(site, f"campus_lamp_{index}", (x, y, 9.85), (1.8, 0.52, 0.20), p["white"])


def style_campus(
    scene: ET.Element,
    yard: CampusServiceCenter,
    vehicle: VehicleConfiguration,
    dock: DockConfiguration,
    parked_collisions: bool,
) -> None:
    """Dress the campus in a fixed display frame, separate from the live plant."""
    world = scene.find("worldbody")
    assert world is not None
    floor = world.find("site[@name='dock_bay_floor']")
    assert floor is not None
    floor.set("rgba", "0 0 0 0")
    target = world.find("site[@name='dock_target']")
    if target is not None:
        target.set("rgba", "0 0 0 0")
    count = len(yard.obstacles(vehicle, dock, parked_collisions=parked_collisions))
    _hide_replaced_dock_and_obstacles(world, count)
    origin = yard.to_dock(Point2D(0, 0))
    site = ET.SubElement(
        world,
        "body",
        name="campus_site",
        pos=_vec(origin.x, origin.y, 0),
        euler=_vec(0, 0, -yard.frame_yaw),
    )
    _campus_paving(site, yard)
    _buildings(site, yard, center=0.0)
    rear_face = ET.SubElement(
        site,
        "body",
        name="campus_west_facade",
        pos=_vec(-yard.terminal_depth, 0, 0),
        euler=_vec(0, 0, pi),
    )
    _box(
        rear_face,
        "west_facade_fascia",
        (0.02, 0, yard.terminal_height - 0.28),
        (0.38, yard.terminal_length + 0.25, 0.62),
        yard.palette["trim"],
    )
    _sign(
        rear_face,
        "west_facade_name",
        "FREIGHT SERVICE CENTER",
        0.23,
        0,
        yard.terminal_height - 0.27,
        0.34,
        yard.palette["white"],
    )
    for door in range(1, yard.doors + 1):
        _, y, side = yard.door_frame(door)
        _door(site if side == 1 else rear_face, yard, door, y=side * y)
    for number, box in enumerate(yard.site_parked(vehicle, dock), 1):
        parent = ET.SubElement(
            site,
            "body",
            name=f"campus_parked_body_{number}",
            pos=_vec(box.x, box.y, 0),
            euler=_vec(0, 0, box.yaw),
        )
        _parked_trailer(
            parent,
            Obstacle(0, 0, box.length, box.width, height=box.height),
            vehicle,
            number,
        )
