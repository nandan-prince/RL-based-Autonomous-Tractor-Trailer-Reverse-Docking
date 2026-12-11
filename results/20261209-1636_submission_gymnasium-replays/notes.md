# Gymnasium submission replays

The six-worker run recorded 51 videos from 26 frozen cases with the original
shipped settings and without retraining. The file `metrics.csv` connects
each outcome and episode fingerprint to the corresponding video and tracking
CSV. Each video shows a following top-down close-up, a fixed overview of the
route, and time and trailer-tail distance to the target at 4x playback.

| Replay group | Docks / runs | Observation |
| --- | ---: | --- |
| Matched compact starts | 17 / 20 | NMPC docked on all ten starts. The arc90 PPO docked on seven. Its offset straight start and both mirrored 90° starts left the bounds. |
| Compact checkpoints on their selected starts | 5 / 6 | The mirrored 90° example left the bounds. |
| Open-yard ladder and NMPC | 7 / 9 | Original-reward B0 jackknifed. NMPC timed out with the Hybrid A* reference at this start. |
| Yard detour and S-curves | 4 / 8 | Four methods docked on the detour. B4 collided and NMPC timed out on both S-curve directions. |
| Clean and high-noise yard probes | 6 / 8 | B3 and NMPC docked on both clean repeats. At high noise, B3 docked twice and NMPC timed out twice. |

Start with the [compact 90° docking clip](../../artifacts/20261209-1636_submission_gymnasium-replays/videos/showcase-arc90-original__compact-arc90-final.mp4), the
[B4 obstacle detour](../../artifacts/20261209-1636_submission_gymnasium-replays/videos/yard-detour__yard-b4-hard-layouts.mp4),
or the [mirrored 90° failure](../../artifacts/20261209-1636_submission_gymnasium-replays/videos/showcase-arc90-mirror__compact-arc90-final.mp4).

## How to use the noise evidence

The two replay seeds come from the archived 100-trial yard robustness
study. Within each archived setting, PPO and NMPC used the same episode
fingerprints on four obstacle layouts. Exact-state docking was 100/100
and 99/100. With the shared fixed-gain observer and Gaussian measurement
noise of 0.20 m and 1° standard deviation, the scores were 99/100 and 70/100.
At 0.40 m and 2°, they were 70/100 and 18/100, with 59 PPO-only docks and
seven NMPC-only docks. Noise affected measured position, heading and hitch
angle. These results describe the selected variant-Q/B3 PPO and the
evaluated maneuver NMPC in the full-size 2D yard. The archived study is
development evidence and used a fixed observer gain of 0.1.

[Archived configuration](../../configs/experiments/20261205-0026_comparison_maneuver-robustness.yaml)
· [Paired archived trials](../20261205-0026_comparison_maneuver-robustness/episodes_noise_filtered.csv)
· [Presentation figure](../../reports/presentation/figures/06_gaussian_measurement_noise_results.png)
