# MuJoCo submission replay handoff

The final batch is pending the revised service-center design and camera
approval. The manifest and case list describe the current frozen replay
plan. The three camera previews use one existing yard-detour maneuver with
the B4 checkpoint in the current checkout. The rig docked in that preview.
The files are under
`artifacts/20261209-1636_submission_mujoco-replays/camera-previews/`.

## Context for the yard design chat

The final demonstration needs room for the full-size tractor-trailer, the
entire marked approach and any forward correction, visible obstacles, and
a clearly identifiable docking bay. Design the service-center layout before
choosing the production camera. Start from the existing
`configs/environments/service_center_dock_v1.yaml` and the shared
`docs/design/vehicle-and-environment-specification.md` contract. The scene
generator is `src/trailer_docking/simulators/mujoco/builder.py`.

Preserve the compact straight and 30°/90° paired start cases as independent
benchmarks. If the revised full-size yard changes collision geometry,
obstacles, bay clearances, or the approach routes, freeze and identify the
new cases explicitly. The existing Gymnasium evidence remains tied to the
original cases. Recheck camera framing on a full frozen maneuver in the
revised scene, including the approach, trailer alignment and final stop,
before recording the batch.
