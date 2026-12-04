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

- Superseded as the shipped preset on the same day by variant Q; see the
  next section.

## 2026-12-04 — Improvement campaign (branch `chris/maneuver-improvements`)

Purpose: address seed reliability, generalization, and the NMPC stalls.
Training outputs are under the ignored `runs/improve1/`; the paired
evaluations are tracked as `20261204-1117_comparison_yard-maneuver-baseline200` and `20261204-1451_comparison_yard-maneuver-generalization`. All PPO runs use the study-7
PPO settings and 2,000,000 steps unless noted. Task/scenario variants:

| Variant | Definition |
|---|---|
| L | Study-7 task, five training layouts |
| N | L with twenty training layouts (five of L plus fifteen generated, fixed seed) |
| P | L without range readings and without the clearance penalty |
| Q | P with the twenty layouts of N |
| R | P with a stall penalty of 50 (equal to the jackknife penalty) |

### Clean baseline: 200 fresh episodes per split

Episode seeds 400000 (training layouts of L) and 500000 (held-out layouts),
never used before this campaign. Success counts out of 200, training /
held-out. "curr" is the three-stage gated curriculum (600k + 500k + 1.2M
steps); "ent" is entropy coefficient 0.01.

| Setup | Per-seed results | Seeds at 0-1 % |
|---|---|---|
| L scratch (seeds 0-4) | 171/157, 176/128, 0/0, 104/93, 0/0 | 2 of 5 |
| L curr (0-2) | 51/30, 153/166, 93/93 | 0 of 3 |
| P scratch (0-2) | 190/186, 100/96, 0/0 | 1 of 3 |
| P curr (0-2) | gate not met in stage 3, 197/196, 155/146 | 1 of 3 without a final policy |
| N scratch (0-7) | 142/113, 196/197, 146/132, 130/93, 0/0, 177/179, 2/2, 137/124 | 2 of 8 |
| N curr (0-2) | gate not met in stage 3, 160/168, 152/149 | 1 of 3 without a final policy |
| N ent (0-6) | 0/0, 179/170, 186/188, 0/0, 193/194, 161/154, 183/166 | 2 of 7 |
| Q scratch (0-2) | 197/197, 146/151, 0/0 | 1 of 3 |
| Q ent (0-4) | 0/0, 0/0, 0/0, 198/197, 0/0 | 4 of 5 |
| R scratch (0-4) | 0/0 on every seed | 5 of 5 |
| NMPC, speed weight 2 | 159/167 | |
| NMPC, speed weight 600 | 198/195 | |
| LQR | 101/97 | |

Observations:

- No training recipe removed non-learning seeds. Pooled over L, N, P and Q
  from scratch, 6 of 19 seeds end at 0-1 %. Such seeds end every episode in a
  stall or jackknife and never reach the dock.
- The stall penalty (R) was a hypothesis for that failure and is refuted:
  all five seeds failed. The option stays in the code, off by default.
- The entropy bonus first appeared to rescue N seeds 4 and 6 (0 and 1 %
  without, 96.5 and 91.5 % with). Over more seeds it did not change the
  failure rate on N (2 of 7 against 2 of 8) and was worse on Q (4 of 5).
  Seeds that learned with it on N were more uniform (77-97 % held-out).
- The curriculum gave no 0 % policies but its final policies sit at 15-84 %
  held-out, except one P seed (98 %); two runs stopped at the last gate.
- Four setups produced a policy at 98 % on both splits (N s1, Q s0,
  Q ent s3, P curr s1), level with the corrected NMPC.
- Mean of successful episodes, best PPO policies against NMPC (weight 600):
  final lateral error 4-9 cm against under 1 cm; maneuver time 52-55 s
  against 83 s; controller time per step about 0.2 ms against 27 ms.

### NMPC stall diagnosis and speed weight

Traced episode (training split, seed 400003): the route joins the start pose
with the planner's 0.2 rad trailer-yaw tolerance, which displaces the
docking point by about 2.6 m at the first gear change; the reverse leg then
starts 0.45 rad off the route heading. With speed weight 2 against position
weight 20, the NMPC plan decelerates to a stop, because reversing first
increases the tracking error over the 8 s horizon. On 40 tuning episodes
(training layouts, seed 600000, not used elsewhere) speed weights 2, 30,
100, 300, 600, 1000 gave 27, 29, 31, 35, 40, 40 successes. The weight is now
600. The planner tolerance was left unchanged because every trained policy
depends on the current routes.

Route analysis on the baseline episodes (weight 2): 7 of 200 training and 11
of 200 held-out episodes failed for NMPC and both learning study-7 seeds.
Their final reverse leg averaged 8 m against 20 m for episodes all solved.

### Zero-shot generalization

Experiment `20261204-1451_comparison_yard-maneuver-generalization`: 100 episodes per case, seed 700000, held-out layouts as
the base. Cases: twelve newly generated layouts; trailer hitch-to-axle 7.5 m
and 10.5 m (nominal 9.0 m); bay width 3.3 m (nominal 3.7 m); wider starts
(standoff 10-32 m, lateral +/-9 m, trailer yaw +/-0.45 rad). Successes out
of 100:

| Method | New layouts | Short trailer | Long trailer | Narrow bay | Wide starts | Total |
|---|---|---|---|---|---|---|
| NMPC (weight 600) | 97 | 92 | 100 | 97 | 94 | 480 |
| Q s0 | 99 | 89 | 100 | 99 | 97 | 484 |
| N s1 | 99 | 93 | 96 | 91 | 95 | 474 |
| P curr s1 | 100 | 87 | 100 | 90 | 96 | 473 |
| N ent s4 | 98 | 81 | 98 | 98 | 94 | 469 |
| Q ent s3 | 99 | 87 | 100 | 70 | 97 | 453 |
| P s0 | 92 | 78 | 96 | 93 | 84 | 443 |
| N ent s2 | 91 | 69 | 96 | 88 | 82 | 426 |
| L s0 (study 7) | 79 | 82 | 71 | 77 | 69 | 378 |
| N s5 | 84 | 61 | 83 | 29 | 83 | 340 |
| LQR | 52 | 40 | 57 | 59 | 47 | 255 |

Caveats:

- The policies entered here were chosen by their baseline results, so each
  row is a selected seed, not a typical one. N s5 (88.5 % / 89.5 % on the
  baseline) shows how far a second-tier seed can fall under shift.
- NMPC and LQR are rebuilt from the changed vehicle geometry; the PPO
  policies are not told about it. This is an information asymmetry.
- The baseline and generalization episodes were each evaluated once per
  policy, but the choice of the preset used both, so a final report
  comparison still needs untouched seeds.
- The NMPC weight was tuned on 40 episodes of the training-layout
  distribution; PPO training settings were not re-tuned in this campaign.
- 2D kinematic plant only.

### Preset

`configs/training/presets/yard_maneuver_ppo_generalizing.yaml` replaces the
study-7 preset: variant Q, seeds 0-2, 2,000,000 steps, entropy 0.0
(experiments `20261204-1235_ppo_yardman8-q-s{0,1,2}`). Q s0 has the highest
generalization total and no collisions on the baseline. The preset's three
runs are the three recorded seeds, one of which did not learn.
