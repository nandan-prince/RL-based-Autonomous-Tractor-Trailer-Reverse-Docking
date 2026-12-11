# NMPC maneuver speed-weight tuning

Purpose: the maneuver NMPC stopped at the start of some reverse legs. Six
values of its speed-tracking weight were tried on 40 episodes of the training
layouts (seed 600000, used for nothing else).

| Speed weight | Successes of 40 | Other outcomes |
|---|---|---|
| 2 | 27 | time_limit 13 |
| 30 | 29 | collision 1, time_limit 10 |
| 100 | 31 | jackknife 1, time_limit 8 |
| 300 | 35 | collision 1, time_limit 4 |
| 600 | 40 | - |
| 1000 | 40 | - |

600 was adopted as `MANEUVER_SPEED_WEIGHT`; 1000 gave the same count.

Caveats:
- 2D kinematic plant only.
- One parameter was varied; the other maneuver NMPC settings are those chosen
  on eight episodes (D-029).
- The tuning episodes use training obstacle layouts with range-reading task
  file L; NMPC does not read the range readings.
- This package was assembled from the saved console logs after the runs; the
  per-episode rows are a faithful parse of those logs.
