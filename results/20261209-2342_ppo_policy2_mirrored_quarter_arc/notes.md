# Matched Policy 1 and Policy 2 mirrored quarter-arc replays

The existing full-size 12 m-radius negative-side fixture mirrors the
start poses, steering, and reference points from the original-side videos.
The recorder verifies those reflections and verifies that Policy 1 and
Policy 2 use the same physical start and route. The controllers keep
their trained action interfaces. The episode fingerprints differ between
policies because the action mode is part of the scenario.

| Backend | Policy 1 | Policy 2 |
| --- | --- | --- |
| Gymnasium | Docked in 110.4 s, path MAE 0.211 m | Docked in 56.0 s, path MAE 0.125 m |
| MuJoCo | Docked in 114.7 s, path MAE 0.223 m | Docked in 59.0 s, path MAE 0.125 m |

All four rollouts recorded zero forward travel. These single-start
replays show differences in time and tracking error on this route.
The compact PPO checkpoint that failed its mirrored 90° probes is
different from the full-size Policy 1 checkpoint used here.

The GIFs and videos are in
`reports/presentation/media/policy1_mirrored_quarter_arc/` and
`reports/presentation/media/policy2_mirrored_quarter_arc/`.
