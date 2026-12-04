# Experiment log

Exploratory record of runs that influenced a design decision. Polished,
verified claims belong in the manuscript; this file keeps the path that led
to them, including invalid and superseded runs. Runs without a tracked result
package under `results/` were development diagnostics whose raw outputs were
kept only in local scratch storage; their numbers are quoted for history and
must not be cited in the report.

All runs below use the maneuver task variant (D-024) on
`full-size-semitrailer-v1` in the service-center yard (D-025), hybrid A*
routes (D-023), per-episode obstacle layouts (D-026), and the 2D plant.
"Frozen episodes" are 50 resolved episodes per split from
`resolve_episodes` (training layouts: seed 300000; held-out layouts: seed
200000), replayed deterministically for every method. Validation tests run by
the training campaign use seed 100000 on training layouts.

## 2026-12-03 — Reward variants A–J (superseded)

| Study | Content | Outcome | Status |
|---|---|---|---|
| 1, 2 | Early reward variants | Stopped before completion after an implementation defect was found; no usable metrics | **Invalid** (implementation) |
| 3 | Variants E–H from scratch, 1M steps | 0–16 % success on frozen training episodes | Superseded |
| sweep | PPO settings on E (entropy, n_steps, gamma) | Best: entropy 0.0, 9/50 | Superseded |
| 4, curr | Variants I, J; gated curriculum on E and I | All four curricula failed the stage-1 gate (0–6 %) | Superseded |
| compare1 | NMPC and LQR on the frozen episodes | NMPC 94 % / 66 %, LQR 54 % / 36 % (train / held-out) | Superseded |

Diagnosis from traced episodes: policies reached the dock misaligned and
hovered in front of the rear wall until the 1500-step limit. Observations
normalized by route length and bay width made sub-metre errors nearly
invisible. This motivated the metric observation scales and the stall
cut-off (D-024 addendum 2) and variants K, L, M.

All of the above ran before the projection fix of D-023 addendum 2 (progress
could jump onto the leg after a gear change). Every number in this section is
superseded.

## 2026-12-03 — Study 5: variants K, L, M from scratch, 1M steps (superseded)

With observation scales and stall cut-off, before the projection fix. K and M:
0 %. L seed 0: 36 % training / 52 % held-out on frozen episodes; L seed 1:
0 %. A gated curriculum on L seed 0 passed all gates and reached 46 % / 46 %;
failures were almost all stalls at gear changes, which led to the projection
defect being found. Superseded by the fix.

## 2026-12-04 — After the projection fix

### compare2 — classical controllers, task E (no stall cut-off)

NMPC 92 % training (4 time limits), 66 % held-out (17 time limits); LQR 58 %
training (20 jackknifes), 40 % held-out. NMPC failures are stalls after gear
changes; no solver failures. A trial of the NMPC speed weight (2, 10, 30) on
30 validation episodes gave 21, 20, 21 successes; the weight was left at 2.

### Study 6 and curriculum 4 — reward L (interrupted)

A machine restart ended these runs. Surviving checkpoints of the
from-scratch runs at about 1.1M steps: seed 0 50 % / 18 %, seed 1 96 % / 52 %
(training / held-out, frozen episodes). The curriculum (600k-step stage 1)
passed stages 1 and 2 on all three seeds and was interrupted in stage 3.
Incomplete; not report evidence.

### Study 7 — reward L from scratch, 2M steps, seeds 0, 1, 2

Experiment IDs `20261204-0941_ppo_yardman7-l-s{0,1,2}-run-1-of-1` (and
`-campaign`), definition `configs/experiments/20261204-0941_ppo_yardman7-l.yaml`,
result packages under `results/`. PPO: learning rate 3e-4, 2048 rollout steps,
batch 256, 10 epochs, gamma 0.995, GAE 0.95, clip 0.2, entropy 0.0; episode
limit 1500 steps; scenario `yard_maneuver_train_l_v1`.

Campaign validation test (50 episodes, seed 100000): seed 0 78 %, seed 1 80 %,
seed 2 0 %.

Paired evaluation on the frozen episodes, experiment
`20261204-1106_comparison_yard-maneuver-l` (all methods on task L, so the
stall cut-off applies to each):

| Method | Training layouts | Held-out layouts | Failure classes (train; held-out) |
|---|---|---|---|
| PPO seed 0 | 45/50 (90 %) | 36/50 (72 %) | 5 time limit; 11 time limit, 2 jackknife, 1 collision |
| PPO seed 1 | 46/50 (92 %) | 30/50 (60 %) | 4 time limit; 10 collision, 9 time limit, 1 jackknife |
| PPO seed 2 | 0/50 | 0/50 | 32 time limit, 17 jackknife, 1 collision; 31 time limit, 19 jackknife |
| NMPC | 46/50 (92 %) | 33/50 (66 %) | 4 time limit; 17 time limit |
| LQR | 29/50 (58 %) | 20/50 (40 %) | 20 jackknife, 1 time limit; 23 jackknife, 5 time limit, 2 collision |

Mean absolute lateral error at success for PPO seeds 0 and 1: 0.04–0.09 m
(tolerance 0.20 m); mean maneuver time at success about 52–54 s.

Interpretation and caveats:

- Two of three seeds learn the task; one does not. Three seeds do not
  estimate the failure rate of training. Report all three.
- The frozen training/held-out episodes were inspected repeatedly while the
  reward, observation and projection were developed, so they are development
  evidence, not an untouched test set. A final comparison needs fresh seeds.
- PPO's held-out failures include collisions (seed 1: 10/50); the classical
  controllers have no obstacle constraints either, and all methods rely on
  the planned route for clearance (D-023).
- Fifty episodes give wide intervals: 72 % and 66 % are not distinguishable.
- 2D kinematic plant only; nothing here is evidence about MuJoCo or a real
  vehicle.
- The settings are saved as the shipped preset
  `configs/training/presets/yard_maneuver_ppo_reward_l.yaml` (seed 0, three
  runs). The preset records inputs; these results are what those inputs
  produced once.
