# MuJoCo counterpart to the noise slide

The two 3D rollouts use the exact frozen episode behind the presentation's
Gymnasium clips, seed 820000, variant-P obstacle layout 3. Both controllers
receive measurements with zero-mean Gaussian noise, standard deviation
0.40 m on position and 2° each on heading and articulation, through the
same fixed-gain observer (0.1). Each rollout seeds the measurement RNG
with the episode seed. Docking is scored from simulator ground truth.

| Controller | Gymnasium outcome | MuJoCo outcome | MuJoCo time (s) |
| --- | --- | --- | ---: |
| Maneuver NMPC | Stalled | Stalled | 59.0 |
| Policy 2 (variant Q / B3) | Docked | Collision | 52.0 |

The 100-trial comparison on the slide is the archived 2D experiment
`20261205-0026_comparison_maneuver-robustness`. The matched MuJoCo
replays illustrate what happened on one transferred episode. The
redesigned truck is rendered from a separate visual model with the
simulation state copied into it. No policy was retrained or retuned.

The MP4s and looping GIFs are in
`reports/presentation/media/mujoco_noise_slide_pair/`.
