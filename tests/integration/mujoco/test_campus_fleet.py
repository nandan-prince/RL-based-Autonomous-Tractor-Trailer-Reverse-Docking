"""Shared-clock actuation, layout correspondence, and inter-rig contacts."""

# ruff: noqa: E402
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from trailer_docking.core.config import load_dock_configuration
from trailer_docking.core.obstacles import obstacle_name
from trailer_docking.environments.campus import CAMPUS_DOCK, CampusDockingEnv
from trailer_docking.simulators.mujoco.adapter import MujocoSimulator
from trailer_docking.simulators.mujoco.builder import DOCK_WALL_GEOMS
from trailer_docking.simulators.mujoco.campus_fleet import CampusFleet, RigAssignment


def test_single_rig_3d_scene_preserves_gymnasium_obstacle_footprints() -> None:
    task = CampusDockingEnv(door=30)
    fleet = CampusFleet((RigAssignment(30),))
    original = MujocoSimulator(
        task.vehicle,
        load_dock_configuration(CAMPUS_DOCK),
        obstacles=task.campus_obstacles,
    )
    original_names = [
        *(obstacle_name(i) for i in range(len(task.campus_obstacles))),
        *DOCK_WALL_GEOMS,
    ]
    assert len(task.obstacles) == len(fleet.tasks[30].obstacles)
    for index, (box, name) in enumerate(
        zip(task.obstacles, original_names, strict=True)
    ):
        geom = fleet.model.geom(obstacle_name(index))
        assert geom.pos[:2] == pytest.approx([box.x, box.y])
        assert geom.size[:2] == pytest.approx([box.length / 2, box.width / 2])
        reference = original.model.geom(name)
        assert geom.pos[:2] == pytest.approx(reference.pos[:2])
        assert geom.size[:2] == pytest.approx(reference.size[:2])
        assert abs(np.dot(geom.quat, reference.quat)) == pytest.approx(1.0)
    local = fleet.controller_context(30).state
    assert local.tractor_pose.x == pytest.approx(task.state.tractor_pose.x)
    assert local.trailer_pose.yaw == pytest.approx(task.state.trailer_pose.yaw)


def test_two_rigs_step_once_and_collide_as_physical_bodies() -> None:
    fleet = CampusFleet()
    moving = np.array([0, -1], dtype=np.float32)
    stopped = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError, match="each unfinished rig"):
        fleet.step({10: moving})
    assert fleet.data.time == 0
    fleet.step({10: moving, 30: stopped})
    assert fleet.data.time == pytest.approx(fleet.vehicle.timing.controller_period)
    assert fleet.tasks[10].simulator.applied_command.target_speed < 0
    assert fleet.tasks[30].simulator.applied_command.target_speed == 0
    assert (
        fleet.controller_context(10).step_index
        == fleet.controller_context(30).step_index
        == 1
    )

    # Force overlapping chassis in the controlled fixture to check the
    # physical collision masks and the outcome recorded from contact pairs.
    a = fleet.model.joint("rig_10_tractor_free").qposadr[0]
    b = fleet.model.joint("rig_30_tractor_free").qposadr[0]
    fleet.data.qpos[b : b + 7] = fleet.data.qpos[a : a + 7]
    fleet.data.qpos[b + 1] += 1
    mujoco.mj_forward(fleet.model, fleet.data)
    fleet.step({10: stopped, 30: stopped})
    assert (10, 30) in fleet.collisions
    assert fleet.outcomes == {10: "collision", 30: "collision"}
    assert fleet.finished
    fleet.reset()
    assert not fleet.finished and not fleet.collisions and fleet.data.time == 0
