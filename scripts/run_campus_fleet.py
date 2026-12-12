"""Run a multi-rig MuJoCo campus demonstration with independent LQR trackers."""

import argparse
from time import monotonic, sleep

from trailer_docking.controllers.lqr import ManeuverLQRController
from trailer_docking.simulators.mujoco.campus_fleet import CampusFleet, RigAssignment


def _run(fleet: CampusFleet, viewer=None) -> None:
    controllers = {door: ManeuverLQRController(fleet.vehicle) for door in fleet.tasks}
    while not fleet.finished and (viewer is None or viewer.is_running()):
        start = monotonic()
        fleet.step(
            {
                door: controller.act(fleet.controller_context(door))
                for door, controller in controllers.items()
                if door not in fleet.outcomes
            }
        )
        if viewer is not None:
            viewer.sync()
            sleep(
                max(0.0, fleet.vehicle.timing.controller_period - (monotonic() - start))
            )
    for door in fleet.tasks:
        print(f"Door {door:02d}: {fleet.outcomes.get(door, 'unfinished')}")
    if fleet.collisions:
        print(
            "Contacts (door, other door or static obstacle)",
            sorted(fleet.collisions, key=repr),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--rig",
        nargs=5,
        action="append",
        metavar=("DOOR", "TAIL_X", "TAIL_Y", "YAW_DEG", "HITCH_DEG"),
    )
    args = parser.parse_args()
    if args.rig:
        assignments = tuple(
            RigAssignment(int(door), (float(x), float(y), float(yaw), float(hitch)))
            for door, x, y, yaw, hitch in args.rig
        )
        fleet = CampusFleet(assignments)
    else:
        fleet = CampusFleet()
    if args.headless:
        _run(fleet)
        return int(
            not all(fleet.outcomes.get(door) == "success" for door in fleet.tasks)
        )
    else:
        import mujoco.viewer

        lookat, distance, azimuth, elevation = fleet.world.cameras()["terminal_aerial"]
        with mujoco.viewer.launch_passive(fleet.model, fleet.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = lookat
                viewer.cam.distance = distance
                viewer.cam.azimuth = azimuth
                viewer.cam.elevation = elevation
            _run(fleet, viewer)
            while viewer.is_running():
                viewer.sync()
                sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
