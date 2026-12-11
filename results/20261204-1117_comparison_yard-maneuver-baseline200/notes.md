# Notes

Deterministic replay of 200 episodes with training obstacle layouts (seed
400000) and 200 with held-out layouts (seed 500000) by every PPO policy of
the 2026-12-04 improvement campaign, the maneuver NMPC with speed weights 2
and 600, and the maneuver LQR. `metrics.csv` merges the per-group outputs;
`setup` names the training recipe and `method` the policy.

- These seeds were unused before the campaign. Each policy was evaluated on
  them once, but the results guided which variants were pursued and which
  preset was shipped, so they are development evidence.
- Policies trained on variants P, Q and R were evaluated with their own
  task file (no range readings); the resolved start, layout and route per
  episode seed are the same physical episode, but fingerprints differ.
- Two curriculum runs (P seed 0, N seed 0) stopped at the stage-3 gate and
  have no row. Rows at 0 successes are kept.
- The copied scripts are development scripts kept for provenance, not
  maintained tools.
- 2D kinematic plant only.
