# Open-bay NMPC docking matrix pilot

One frozen start per condition was evaluated headlessly. The 30° and 90°
mirrored starts, offsets, and reference paths are exact reflections of the
corresponding original-side cases. The frozen episodes are shared across
the 2D and 3D plants.

NMPC docked the trailer in all ten Gymnasium cases and all ten MuJoCo cases,
with five full-rig finishes in each plant. All five offset starts per plant
returned to the 0.10 m tracking corridor for at least one second. There were
no solver failures, collisions, jackknifes, or controller calls exceeding
100 ms. The maximum cell-level 95th-percentile controller time was 5.2 ms.
See `scorecard.csv` for segment
tracking errors, recovery distance, outcomes, and timings, and `metrics.csv`
for per-episode values.

An earlier diagnostic run, `20261205-0155_comparison_docking-baseline-pilot`,
recorded a steering measurement of approximately 0.50043 rad near the
first MuJoCo offset-run solver failure, above the 0.50000 rad command limit.
The measured initial state is now fixed as observed, with the angle limit
applied to future prediction states beginning at the first step. The
steering-rate, command, and articulation constraints retain their limits.

The single-start cells are feasibility checks. They do not estimate
held-out success rates or comparative performance against PPO.
