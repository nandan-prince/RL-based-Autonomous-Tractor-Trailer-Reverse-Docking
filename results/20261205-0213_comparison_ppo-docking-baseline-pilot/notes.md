# PPO-only docking matrix pilot

This run evaluates the final checkpoint from
`20261204-2326_ppo_arc90-full-rig-mirrored-run-1-of-1` without retraining.
Every Gymnasium and MuJoCo episode fingerprint matches the corresponding
NMPC episode in `20261205-0159_comparison_docking-baseline-pilot-exact-mirrors`.
There are five nominal and five 0.35 m offset episodes per simulator.

PPO docked in 7 of 10 Gymnasium episodes and 6 of 10 MuJoCo episodes,
including four and three full-rig finishes, respectively. It docked in
four nominal episodes in each plant and in three offset episodes in
Gymnasium and two in MuJoCo. All seven failures were workspace exits.

`scorecard.csv` retains the same baseline metrics and includes
`mean_successful_maneuver_s` for successful docks. For a condition with no
dock, that field is empty. `mean_maneuver_time` includes failures measured
through termination. NMPC-specific solve status is blank in the PPO control
traces because PPO does not run a numerical solver.

This single-start pilot is exploratory. No held-out comparison or
component ablation is inferred from these results.

The IEEE report scorecard uses [paired aggregates](report_comparison_metrics.csv).
For each plant, the tracking and maneuver-time summaries use the intersection
of the two methods' successful starts. The online latency percentile pools
all control calls from the saved per-step traces, including on failed runs.
