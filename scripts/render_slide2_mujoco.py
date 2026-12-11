"""Render slide 2 stills using the reviewed truck styling and frozen yard layout."""

from math import cos, hypot, pi, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import yaml
from PIL import Image

from trailer_docking.evaluation.episodes import ResolvedEpisode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.simulators.mujoco.builder import (
    build_scene_xml,
    obstacle_geom_name,
)
from trailer_docking.visualization.render3d import MujocoFrameRenderer

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "results/20261209-1636_submission_mujoco-replays/resolved_cases.yaml"
OUT = ROOT / "reports/presentation/figures/mujoco_yard"
BLUE = "0.16 0.36 0.72 1"
DARK = "0.12 0.16 0.21 1"
FRAME = "0.14 0.18 0.23 1"


def vector(*values):
    return " ".join(f"{value:.8g}" for value in values)


def decoration(parent, name, shape, color, **attributes):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=shape,
        rgba=color,
        mass="0",
        contype="0",
        conaffinity="0",
        **attributes,
    )


def wheel_skirt(asset, vehicle, bottom, top):
    tractor, wheel = vehicle.tractor, vehicle.wheels
    radius = hypot(wheel.radius, wheel.width / 2) + 0.05 * wheel.radius
    low, high = tractor.footprint_x.minimum, tractor.footprint_x.maximum
    xs = sorted(
        {
            low,
            high,
            *(
                x
                for axle in (0.0, tractor.wheelbase)
                for index in range(25)
                if low < (x := axle - radius * cos(pi * index / 24)) < high
            ),
        }
    )
    thickness = 0.06 * tractor.body_width
    vertices, faces = [], []
    for x in xs:
        arch = max(
            sqrt(max(0.0, radius**2 - (x - axle) ** 2))
            for axle in (0.0, tractor.wheelbase)
        )
        z = max(bottom, wheel.radius + arch) if arch > 0.0 else bottom
        z = min(z, top - 0.025)
        vertices.extend(
            (x, -thickness, z, x, thickness, z, x, thickness, top, x, -thickness, top)
        )
    faces.extend((0, 2, 1, 0, 3, 2))
    for i in range(len(xs) - 1):
        for j in range(4):
            a, b = 4 * i + j, 4 * i + (j + 1) % 4
            faces.extend((a, b, b + 4, a, b + 4, a + 4))
    last = 4 * (len(xs) - 1)
    faces.extend((last, last + 1, last + 2, last, last + 2, last + 3))
    ET.SubElement(
        asset,
        "mesh",
        name="tractor_wheel_skirt_shape",
        vertex=vector(*vertices),
        face=" ".join(map(str, faces)),
    )


def style_truck(scene, vehicle):
    asset = scene.find("asset")
    body = scene.find("./worldbody/body[@name='tractor_body']")
    trailer_body = body.find("body[@name='trailer_body']")
    body.find("geom[@class='chassis']").set("rgba", "0 0 0 0")
    trailer_body.find("geom[@class='chassis']").set("rgba", "0.85 0.85 0.88 1")
    tractor, trailer, wheel = vehicle.tractor, vehicle.trailer, vehicle.wheels
    rear, nose = tractor.footprint_x.minimum, tractor.footprint_x.maximum
    width, height, bottom = (
        tractor.body_width,
        tractor.body_height,
        tractor.body_bottom_height,
    )
    roof = bottom + height
    sweep = hypot(trailer.front_overhang, trailer.body_width / 2)
    cab_back = min(
        tractor.hitch_longitudinal + sweep + 0.10 * width,
        nose - 0.40 * tractor.footprint_x.span,
    )
    hood_back = cab_back + 0.52 * (nose - cab_back)
    coupling_top = min(trailer.body_bottom_height, tractor.hitch_height)
    deck_top = min(bottom + 0.24 * height, coupling_top - 0.08 * height)
    deck_bottom = min(bottom, deck_top - 0.10 * height)
    ET.SubElement(
        asset,
        "mesh",
        name="tractor_hood_shape",
        scale=vector(nose - hood_back, width, bottom + 0.52 * height - deck_top),
        vertex=(
            "0 -.5 0  0 .5 0  0 .5 1  0 -.5 1 1 -.36 0  1 .36 0  1 .36 .58  1 -.36 .58"
        ),
        face=(
            "0 3 2  0 2 1  4 5 6  4 6 7  0 1 5  0 5 4 "
            "3 7 6  3 6 2  0 4 7  0 7 3  1 2 6  1 6 5"
        ),
    )
    decoration(
        body,
        "tractor_deck_visual",
        "box",
        DARK,
        pos=vector((rear + nose) / 2, 0, (deck_top + deck_bottom) / 2),
        size=vector((nose - rear) / 2, 0.33 * width, (deck_top - deck_bottom) / 2),
    )
    decoration(
        body,
        "tractor_cab_visual",
        "box",
        BLUE,
        pos=vector((cab_back + hood_back) / 2, 0, (deck_top + roof) / 2),
        size=vector((hood_back - cab_back) / 2, width / 2, (roof - deck_top) / 2),
    )
    decoration(
        body,
        "tractor_hood_visual",
        "mesh",
        BLUE,
        mesh="tractor_hood_shape",
        pos=vector(hood_back, 0, deck_top),
    )
    decoration(
        body,
        "tractor_windshield_visual",
        "box",
        DARK,
        pos=vector(hood_back, 0, bottom + 0.76 * height),
        size=vector(0.012 * width, 0.40 * width, 0.15 * height),
    )
    decoration(
        body,
        "tractor_coupling_visual",
        "box",
        FRAME,
        pos=vector(
            tractor.hitch_longitudinal,
            tractor.hitch_lateral,
            (deck_top + coupling_top) / 2,
        ),
        size=vector(
            0.42 * wheel.radius, 0.6 * wheel.radius, (coupling_top - deck_top) / 2
        ),
    )
    wheel_skirt(asset, vehicle, deck_bottom, deck_top)
    for name, sign in (("left", 1), ("right", -1)):
        decoration(
            body,
            f"tractor_{name}_skirt_visual",
            "mesh",
            FRAME,
            mesh="tractor_wheel_skirt_shape",
            pos=vector(0, sign * 0.37 * width, 0),
        )
        height = (trailer.body_bottom_height - wheel.radius) / 2
        decoration(
            trailer_body,
            f"trailer_{name}_suspension_visual",
            "box",
            FRAME,
            pos=vector(
                -trailer.hitch_to_axle,
                sign * 0.27 * trailer.axle_track,
                wheel.radius - tractor.hitch_height + height,
            ),
            size=vector(0.5 * wheel.radius, 0.32 * wheel.radius, height),
        )
    for parent, name, x, z, track in (
        (body, "front", tractor.wheelbase, wheel.radius, tractor.front_track),
        (body, "drive", 0, wheel.radius, tractor.rear_track),
        (
            trailer_body,
            "trailer",
            -trailer.hitch_to_axle,
            wheel.radius - tractor.hitch_height,
            trailer.axle_track,
        ),
    ):
        decoration(
            parent,
            f"{name}_axle_visual",
            "cylinder",
            "0.33 0.36 0.40 1",
            pos=vector(x, 0, z),
            zaxis="0 1 0",
            size=vector(0.23 * wheel.radius, track / 2),
        )


def check_model(original, styled, obstacles):
    for field in ("body_mass", "body_inertia", "body_ipos", "jnt_pos", "qpos0"):
        expected = getattr(original, field)
        actual = getattr(styled, field)
        np.testing.assert_allclose(
            expected,
            actual[: original.nbody] if field.startswith("body_") else actual,
            atol=1e-10,
        )
    assert np.all(styled.body_weldid[original.nbody :] == 0)
    original_names = {original.geom(index).name for index in range(original.ngeom)}
    for index in range(styled.ngeom):
        geom = styled.geom(index)
        if geom.name not in original_names:
            assert geom.contype[0] == geom.conaffinity[0] == 0, geom.name
        else:
            base = original.geom(geom.name)
            for field in ("pos", "size", "quat", "contype", "conaffinity"):
                np.testing.assert_array_equal(
                    getattr(base, field), getattr(geom, field)
                )
    for index, obstacle in enumerate(obstacles):
        box = styled.geom(obstacle_geom_name(index))
        np.testing.assert_allclose(box.pos[:2], (obstacle.x, obstacle.y))


def main():
    cases = yaml.safe_load(CASES.read_text())
    case = next(item for item in cases if item["case"] == "yard-detour")
    episode = ResolvedEpisode.from_dict(case["episode"])
    built = Scenario.from_dict(case["scenario"]).build()
    xml = build_scene_xml(
        built.vehicle,
        built.dock,
        tractor_pose=episode.tractor_pose,
        obstacles=built.obstacles,
    )
    scene = ET.fromstring(xml)
    style_truck(scene, built.vehicle)
    ET.SubElement(scene.find("visual"), "global", offwidth="1920", offheight="1080")
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    check_model(mujoco.MjModel.from_xml_string(xml), model, built.obstacles)
    data = mujoco.MjData(model)
    data.joint("hitch_yaw").qpos[0] = episode.trailer_yaw - episode.tractor_pose.yaw
    mujoco.mj_forward(model, data)

    OUT.mkdir(parents=True, exist_ok=True)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    renderer = MujocoFrameRenderer(model, width=1920, height=1080)
    try:
        for name, lookat, distance, azimuth, elevation in (
            ("01_yard_oblique", (24, 6, 0.5), 59, 113, -51),
            ("02_truck_three_quarter", (42, 15, 1.3), 32, 165, -29),
            ("03_yard_overhead", (25, 8, 0), 68, 90, -88),
            ("04_truck_detail", (48, 22, 1.5), 22, 222, -24),
        ):
            camera.lookat[:] = lookat
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            image = renderer.render(data, episode.reference_path.points, camera=camera)
            Image.fromarray(image).save(OUT / f"{name}.png")
    finally:
        renderer.close()
    print(f"Saved four PNGs from {case['case']}, seed {episode.seed}, in {OUT}")


if __name__ == "__main__":
    main()
