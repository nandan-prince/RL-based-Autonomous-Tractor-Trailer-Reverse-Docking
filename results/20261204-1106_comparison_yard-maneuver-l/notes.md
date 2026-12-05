# Notes

Paired deterministic replay of 50 frozen training-layout and 50 frozen
held-out-layout episodes of the yard maneuver task (reward/task variant L)
by the three study-7 PPO policies, the maneuver NMPC and the maneuver LQR.
Every method received the same resolved start, obstacle layout and planned
route per episode (`episode_fingerprint` in `metrics.csv`).

Validity and caveats:

- Development evidence. These episode seeds were inspected repeatedly while
  the reward, observation scales and route projection were being changed, so
  neither split is an untouched test set.
- A first attempt of this evaluation crashed on a relative bundle path before
  writing output; this package is the complete rerun. The classical outcome
  counts printed by the crashed attempt were identical.
- The diff hash in the manifest was taken after documentation and result
  files were added; it covers `src` and `configs` only and is not a hash of
  the exact tree at run time. No source file changed between run and hash.
- PPO seed 2 did not learn (0/100) and is kept.
- 50 episodes per split: differences of a few episodes between PPO and NMPC
  are within sampling noise.
- 2D kinematic plant only.
