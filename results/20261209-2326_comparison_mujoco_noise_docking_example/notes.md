# Successful Policy 2 example at the strongest noise level

Seed 820002 is the first successful result from the prespecified eligible
seed list in `20261209-2325_comparison_mujoco_noise_demo_search`. It
matches an archived level-5 Gymnasium trial exactly by episode fingerprint.
Policy 2 and NMPC replayed the same 3D start, route, obstacle layout,
0.40 m position noise, 2° heading and articulation noise, and the shared
fixed-gain observer (gain 0.1).

| Controller | Archived 2D | Matched MuJoCo |
| --- | --- | --- |
| Policy 2 | Docked at 64.8 s | Docked collision-free at 70.8 s |
| Maneuver NMPC | Stalled at 120.7 s | Stalled at 118.6 s |

Policy 2's final trailer-tail distance to the target in MuJoCo was 0.174 m.
The recording is a selected example. The 70/100 and 18/100 numbers are
from the archived 100-trial Gymnasium comparison.

The media directory `reports/presentation/media/mujoco_noise_docking_example/`
contains both original MP4s, GIFs, and smaller `_slides.gif` derivatives.
