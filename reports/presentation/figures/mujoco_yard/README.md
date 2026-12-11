# Slide 2 MuJoCo stills

The images show the frozen `yard-detour` start (seed 500000), the full-size
semitrailer, and the two obstacles from
`configs/scenarios/b4_probes/planner_detour_v1.yaml`, adapted from Chris's
blocked-route demonstration.

The render script recreates the reviewed cab, tapered hood, coupling deck,
wheel arches, axles, and suspension as visual geometry. It builds on the
existing MuJoCo scene and verifies the mass properties and original contact
geometry before capturing the images. The PNGs illustrate the start pose
and route. No policy was evaluated for these captures.

Regenerate from the repository root with
`python scripts/render_slide2_mujoco.py` using the project environment and
a working MuJoCo graphics context.
