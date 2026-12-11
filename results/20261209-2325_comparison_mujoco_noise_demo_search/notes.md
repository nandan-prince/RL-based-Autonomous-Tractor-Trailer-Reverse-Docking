# Selecting a noisy MuJoCo presentation example

At the strongest existing noise level, the search tried the 16 lowest
archived seeds starting at 820001 for which Policy 2 docked and NMPC failed
in Gymnasium. It kept the B3 checkpoint, full-size yard, observer gain
0.1 and the 0.40 m / 2° measurement noise settings. Seed 820002 was the
lowest eligible seed to dock in MuJoCo and was selected for recording.
The archived and regenerated episode fingerprints match for that seed.

The full screen is saved in `metrics.csv`. The candidate set was selected
on previous 2D outcomes, and the recording was selected on a 3D success.
The screen supports a successful example for the presentation. The
100-trial 2D sweep remains the quantitative comparison.
