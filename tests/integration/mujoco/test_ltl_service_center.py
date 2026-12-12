"""Verify the service-center occupancy and MuJoCo collision modes."""

from math import pi
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from trailer_docking.core.config import (
    load_dock_configuration,
    load_vehicle_configuration,
)
from trailer_docking.core.obstacles import obstacle_name
from trailer_docking.core.state import Point2D
from trailer_docking.evaluation.scenarios import assembled_start
from trailer_docking.simulators.mujoco.service_center import (
    ServiceCenter,
    style_service_center,
)
from trailer_docking.simulators.mujoco.service_center_campus import (
    CampusServiceCenter,
    style_campus,
)

mujoco = pytest.importorskip("mujoco")

from trailer_docking.simulators.mujoco.adapter import MujocoSimulator  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
LAYOUT = CONFIGS / "environments/ltl_service_center_v1.yaml"
DOCK = CONFIGS / "environments/service_center_dock_v1.yaml"
VEHICLE = CONFIGS / "vehicles/full_size_semitrailer_v1.yaml"
CAMPUS = CONFIGS / "environments/ltl_service_center_40_v1.yaml"


def test_open_door_and_gate_share_the_layout_manifest() -> None:
    yard = ServiceCenter.load(LAYOUT, door=7)
    dock = load_dock_configuration(DOCK)
    manifest = yard.manifest(dock)
    assert len(manifest) == 12
    assert manifest[6]["availability"] == "assigned"
    assert manifest[6]["goal_pose"] == [0.75, 0.0, 0.0]
    assert sum(item["occupied"] is True for item in manifest) == 7
    with pytest.raises(ValueError, match="free numbered dock"):
        ServiceCenter.load(LAYOUT, door=8)
    front = [fence for fence in yard.fences() if fence.x == yard.yard_depth]
    gate = yard.center + yard.gate_center
    assert front[1].y - front[1].width / 2 == pytest.approx(gate + yard.gate_width / 2)
    assert front[0].y + front[0].width / 2 == pytest.approx(gate - yard.gate_width / 2)


@pytest.mark.parametrize("physical", [True, False])
def test_parked_trailer_visuals_and_collision_switch(physical: bool) -> None:
    yard = ServiceCenter.load(LAYOUT)
    vehicle = load_vehicle_configuration(VEHICLE)
    dock = load_dock_configuration(DOCK)
    physical_boxes = yard.obstacles(vehicle, dock, parked_collisions=physical)
    sim = MujocoSimulator(vehicle, dock, obstacles=physical_boxes)
    scene = ET.fromstring(sim.xml)
    style_service_center(scene, yard, vehicle, dock, physical)
    displayed = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    assert displayed.nq == sim.model.nq and displayed.nu == sim.model.nu
    assert displayed.geom("parked_01_van").contype[0] == 0
    assert displayed.geom("parked_09_van").conaffinity[0] == 0
    assert len(physical_boxes) == (23 if physical else 14)
    for visual in (
        "door_01_shutter",
        "door_12_shutter",
        "terminal_shell",
        "access_road",
    ):
        assert displayed.geom(visual).id >= 0

    target, target_yaw = assembled_start(
        vehicle.geometry, dock.geometry.target_position, 0.0, 0.0
    )
    sim.reset(target, target_yaw)
    assert not sim.wall_contacts()
    occupied = yard.parked(vehicle, dock)[0]
    parked_tail = Point2D(occupied.x - occupied.length / 2, occupied.y)
    pose, yaw = assembled_start(vehicle.geometry, parked_tail, 0.0, 0.0)
    sim.reset(pose, yaw)
    assert bool(sim.wall_contacts()) == physical


def test_campus_assignments_preserve_site_pose_and_parked_footprints() -> None:
    east = CampusServiceCenter.load(CAMPUS, door=10)
    west = CampusServiceCenter.load(CAMPUS, door=30)
    dock = load_dock_configuration(DOCK)
    vehicle = load_vehicle_configuration(VEHICLE)
    manifest = east.manifest(dock)
    assert len(manifest) == 40
    assert manifest[9]["approach_heading_rad"] == 0
    assert manifest[29]["approach_heading_rad"] == pi
    assert manifest[9]["goal_pose"][0] == 0.75
    assert manifest[29]["goal_pose"][0] == -30.75
    assert west.manifest(dock)[29]["availability"] == "assigned"
    start = Point2D(42.0, -105.0)
    assert west.to_site(west.to_dock(east.to_site(east.to_dock(start)))) == start
    assert west.bounds()[0].span * west.bounds()[1].span == 64_000
    for a, b in zip(
        east.parked(vehicle, dock), west.parked(vehicle, dock), strict=True
    ):
        assert west.reframe_obstacle(a, east).to_dict() == pytest.approx(b.to_dict())


def test_campus_has_both_facades_and_clear_selected_rear_door() -> None:
    yard = CampusServiceCenter.load(CAMPUS, door=30)
    dock = load_dock_configuration(DOCK)
    vehicle = load_vehicle_configuration(VEHICLE)
    obstacles = yard.obstacles(vehicle, dock)
    sim = MujocoSimulator(vehicle, dock, obstacles=obstacles)
    scene = ET.fromstring(sim.xml)
    style_campus(scene, yard, vehicle, dock, True)
    assert scene.find("./worldbody/geom[@name='ground']").get("material") == "yard"
    assert scene.find("./asset/texture[@type='skybox']") is None
    display = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    assert display.nq == sim.model.nq and display.nu == sim.model.nu
    paving = display.geom("campus_asphalt")
    assert tuple(paving.size[:2] * 2) == pytest.approx((200.0, 320.0))
    assert paving.contype[0] == paving.conaffinity[0] == 0
    ground = display.geom("ground")
    assert ground.type[0] == mujoco.mjtGeom.mjGEOM_PLANE
    assert ground.conaffinity[0] == sim.model.geom("ground").conaffinity[0] == 1
    assert scene.find(".//geom[@name='east_concrete']") is None
    assert scene.find(".//geom[@name='west_concrete']") is None
    assert display.geom("door_01_shutter").id != display.geom("door_40_shutter").id
    assert display.geom("parked_01_van").rgba[3] == 1
    parked_box = obstacle_name(len(obstacles) - 1)
    collision = display.geom(parked_box)
    assert collision.rgba[3] == display.geom(f"{parked_box}_visual").rgba[3] == 0
    assert collision.conaffinity[0] == sim.model.geom(parked_box).conaffinity[0] == 2
    assert tuple(collision.size) == tuple(sim.model.geom(parked_box).size)
    pose, yaw = assembled_start(
        vehicle.geometry, dock.geometry.target_position, 0.0, 0.0
    )
    sim.reset(pose, yaw)
    assert not sim.wall_contacts()
