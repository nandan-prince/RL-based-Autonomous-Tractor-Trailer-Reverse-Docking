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
  `configs/training/presets/yard_maneuver_ppo_reward_l.yaml` (seed 0, three runs; the file was later removed in favour of `yard_maneuver_ppo_generalizing.yaml`). The preset records inputs; these results are what those inputs
  produced once.

- Superseded as the shipped preset on the same day by variant Q; see the
  next section.

## 2026-12-04 — Improvement campaign (commit 31f55ce on `chris/maneuver-obstacle-reward`)

Purpose: address seed reliability, generalization, and the NMPC stalls.
Training outputs are under the ignored `runs/improve1/`; the paired
evaluations are tracked as `20261204-1117_comparison_yard-maneuver-baseline200` and `20261204-1451_comparison_yard-maneuver-generalization`. All PPO runs use the study-7
PPO settings and 2,000,000 steps unless noted. Task/scenario variants:

| Variant | Definition |
|---|---|
| L | Study-7 task, six training layouts (one of them empty) |
| N | L with twenty training layouts (the six of L plus fourteen generated, fixed seed) |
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
  final lateral error 3-9 cm against under 1 cm; maneuver time 52-56 s
  against 83 s; controller time per step about 0.2 ms against 27 ms.

### NMPC stall diagnosis and speed weight

Traced episode (training split, seed 400003): the route joins the start pose
with the planner's 0.2 rad trailer-yaw tolerance, which displaces the
docking point by about 2.6 m at the first gear change; the reverse leg then
starts 0.45 rad off the route heading. With speed weight 2 against position
weight 20, the NMPC plan decelerates to a stop, because reversing first
increases the tracking error over the 8 s horizon. On 40 tuning episodes
(training layouts, seed 600000, not used elsewhere) speed weights 2, 30,
100, 300, 600, 1000 gave 27, 29, 31, 35, 40, 40 successes (experiment `20261204-1257_nmpc_maneuver-speed-weight-tuning`). The weight is now
600. The planner tolerance was left unchanged because every trained policy
depends on the current routes.

Route analysis on the baseline episodes (weight 2): 7 of 200 training and 11
of 200 held-out episodes failed for NMPC and both learning study-7 seeds.
Their final reverse leg averaged 8 m against 20 m for episodes all solved.

### Zero-shot generalization

Experiment `20261204-1451_comparison_yard-maneuver-generalization`: 100 episodes per case, seed 700000, held-out layouts as
the base. Cases: twelve newly generated layouts; trailer hitch-to-axle 7.5 m
and 10.5 m (nominal 9.0 m); bay width 3.3 m (nominal 3.7 m); wider starts
(standoff 10-32 m, lateral +/-9 m, trailer yaw +/-0.45 rad, articulation +/-0.08 rad). Successes out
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

## 2026-12-04 — Audit of the maneuver campaign

Three independent read-only reviews (code, records against saved data,
methodology) and a second pass over the resulting fixes. No new experiment;
the checks below are software checks.

- Every headline number in this log, the decisions file, the preset note and
  the paper was recomputed from the tracked `metrics.csv` files and matched.
  Wording and count slips were corrected (six and fourteen layouts, not five
  and fifteen; which four policies reached 98 %; a branch name).
- The NMPC speed-weight tuning was packaged from its saved logs as
  `20261204-1257_nmpc_maneuver-speed-weight-tuning`.
- Code fixes: maneuver NMPC speed state and yaw continuity (D-029
  addendum 2); stalls and planner fallbacks recorded in results, and the
  stall cut-off releasing reward potentials (D-024 addendum 4).
- After the NMPC fixes the 40 tuning episodes were re-run in 2D: 40 of 40,
  with step counts identical to the tuning package (log under the ignored
  `runs/improve1/nmpc-cmdspeed/`).
- In twelve tracked manifests of the 0941 and 1235 packages a local absolute
  path in the recorded command was replaced by `<repo>/` or
  `<local-scratch>/`; those entries are therefore no longer literal. The
  original strings remain in the git history.
- Findings left open are recorded as Q-013 and in D-029 addendum 2: no
  untouched test set, best-seed selection, the cruise-speed confound in
  maneuver time, unversioned maneuver NMPC constants, and training packages
  missing for most of the campaign's policies.
- Planner fallback over the evaluated episodes, counted by re-resolving
  them: 0 of 200 on each baseline split, 0 of 100 on the short-trailer and
  new-layout cases, and 1 of 100 on the wide-start case (seed 700088), an
  episode every method failed.

## 2026-12-05 — Hard layouts, training settings, and robustness (uncommitted working tree on 21651b2)

Two packages. All runs 2D, deterministic, 100 episodes per case unless
stated; within a condition every method replays the same resolved episodes.

### Variant S: hard layouts with a one-time test (`20261204-1905_comparison_yard-maneuver-hard-layouts`)

Question: does the maneuver comparison hold on wide start headings and
denser layouts, with selection on validation and an untouched test set?

Validation (seed 810000), successes of 100: NMPC 95, LQR 36, the shipped Q
policy without retraining 80.

PPO training, successes of 100 on validation for the final checkpoint of
each seed, and the best checkpoint that was scored:

| Arm | Final | Best scored |
|---|---|---|
| From scratch on S, earlier settings, 3M steps (5 seeds) | 0, 0, 0, 66, 0 | 66 |
| Warm start from the Q policy, earlier settings, 2M (3) | 58, 18, 39 | 84, 91, 82 |
| From scratch on T, D-031 settings, 3M (3) | 0, 0, 0 | not scored |
| Warm start on T, D-031 settings, 2M (3) | 23, 13, 0 | 67, 81, 87 |
| Staged t1, t2, t on D-031 settings, 3.5M (3) | 87, 8, 83 | 89, 8, 85 |

Test (seed 850000, run once after freezing the choices of the D-030
addendum), successes of 100 with Wilson 95 % intervals: NMPC 97
(91.6-99.0); validation-selected PPO 96 (90.2-98.4); staged PPO finals 91,
12, 91; Q policy without retraining 88 (80.2-93.0); LQR 50 (40.4-59.6).
NMPC and the selected PPO policy disagree on 5 episodes (3 and 2).

Observed:

- The selected PPO checkpoint is level with NMPC on the test set, but it is
  the best of 146 scored checkpoints; a training run's final checkpoint is
  far less reliable (table above).
- The D-031 settings did not stabilise training. Scratch runs still ended at
  0 and warm starts still ended at 0-23.
- Warm-started runs swing between about 85 and 0 from one scored checkpoint
  to the next (scored every 100k or 200k steps). In the 33 scored warm-start
  checkpoints with 50 or more collisions, 2279 of 2337 collisions (97.5 %)
  are at the rear wall, 0.45-0.70 m past the docking point; 68 % of all are
  outside the lateral or heading tolerance at contact. Eight-episode traces
  (not packaged) showed the trailer crossing the docking point 0.22-0.28 m
  off-line against a 0.20 m tolerance.
- Staged training gave the only good final checkpoints (two of three seeds).
  The cause is not isolated: stage t1 ended at 0 % training success for all
  three seeds, each stage restarts optimizer, schedule and normalization, and
  the staged arm trained longer.

Not established: that PPO matches NMPC in general on this distribution; that
the curriculum is what helped. Seeds 0-2 with eight copies share most
first-episode starts and are not fully independent.

### Robustness sweeps (`20261205-0026_comparison_maneuver-robustness`)

Question: under which departures from the nominal task does the ordering of
the methods change? Held-out variant-P episodes (seed 820000); the PPO policy
is the shipped Q policy, the best seed of its campaign. No method was trained
or tuned for any of these conditions.

Sensor noise (D-032), successes of 100. Levels L1-L5 are 0.02, 0.05, 0.10,
0.20, 0.40 m in position with 0.1, 0.25, 0.5, 1, 2 degrees in heading and
articulation:

| | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| NMPC, raw measurement | 99 | 97 | 74 | 2 | 0 | 0 |
| NMPC, observer | - | 99 | 98 | 98 | 70 | 18 |
| PPO, raw | 100 | 100 | 100 | 100 | 94 | 45 |
| PPO, observer | - | 100 | 100 | 100 | 99 | 70 |
| LQR, raw | 49 | 46 | 42 | 33 | 0 | 0 |
| LQR, observer | - | 50 | 49 | 49 | 44 | 23 |

The observer gain 0.1 was the best of 0.1, 0.2, 0.4 for NMPC on 30 separate
episodes at L3 (28, 25, 20 of 30; seed 830000). With the observer the two
methods are level through L3; at L4 and L5 the PPO policy succeeds on 30 and
59 episodes that NMPC fails, against 1 and 7 the other way.

Trailer length (plant changed, NMPC and LQR keep 9 m; starts and routes are
generated for the true length, so each row is its own episode set),
successes of 100:

| Plant | NMPC | PPO | LQR |
|---|---|---|---|
| 7 m | 0 | 91 | 33 |
| 8 m | 1 | 100 | 47 |
| 10 m | 64 | 99 | 54 |
| 11 m | 47 | 96 | 59 |

Matched cruise speed: NMPC at cruise fraction 0.8 and 1.0 succeeds on 100
and 100 with mean times 62.8 s and 51.9 s; the PPO policy takes 52.1 s and
NMPC at the shipped 0.6 takes 81.9 s.

Online compute, mean per step: NMPC 29 ms, PPO 0.24 ms, LQR 0.06 ms, with a
100 ms control period.

Speed on entering the success region: PPO 1.00 m/s in 30 of 30 traced
episodes with 6.3 cm mean lateral error; NMPC 0.48 m/s and LQR 0.54 m/s with
under 1 mm.

PPO trained on noise and trailer lengths (variant U, 3 seeds, warm start,
1.5M steps), successes of 100 at nominal / L4 raw / 7 m trailer: checkpoints
at 100k steps 47/22/22, 99/84/86, 100/97/98; final checkpoints 23/44/4,
0/0/0, 1/2/4. The starting policy scores 100/94/91.

PPO without route information (variant V, 3 seeds from scratch, 3M steps):
0 of 100 for each seed, 89-98 episodes stalled, 0 % training success over
the last 200 episodes.

Observed:

- Fed raw measurements, NMPC fails at noise the PPO policy tolerates. Behind
  a simple observer that gap closes through L3 and reopens above it.
- A wrong trailer length breaks this NMPC far more than the PPO policy.
- On this episode set the PPO time advantage is the hand-set NMPC cruise
  fraction; the matched-speed run was not repeated on variant S.
- Continued training on variant U ended with worse policies than it started
  from, and training without a route did not learn. Neither has a control
  arm: warm starts on S degraded the same way without randomization.

Not established, and required before any of this is a claim:

- The mismatch result confounds control with information: the PPO
  observation is built from the true trailer geometry, while NMPC rebuilds
  the trailer rear from its believed length (Q-015).
- The observer is a three-value pilot, not a tuned estimator; NMPC cost
  weights were not retuned for noise; L4 and L5 exceed the one sourced
  accuracy figure.
- One PPO policy, the best of its seeds. One evaluation seed. 2D only.
- The episode set also chose the shipped preset earlier, and conditions were
  chosen while looking at results. Development evidence.

### Software checks

Third audit pass over the code added for D-031 and D-032; fixes for a MuJoCo
steering reading just past its limit under noise, the seed guard with
several copies, range readings under noise, and the fixed-speed NMPC's
initial articulation bound. 643 tests pass (window test excluded), with
lint, format and type checks clean. No sweep above runs through the fixed
paths.

## 2026-12-05 — Fine-tuning stability and true-length baselines (working tree on 01fb7ed)

Package `20261205-1135_ppo_maneuver-finetune-stability`; details and caveats in its `notes.md`. All PPO runs warm-start
from the shipped variant-Q policy with seeds 0, 1, 2 and one environment copy.

Observed (successes of 100, 2D, deterministic):

- **Control arm.** The Q policy trained for 1.5M more steps on its own task
  at learning rate 3e-4, scored on held-out P at 100k / 500k / 1M / final:
  100 / 70 / 99 / 93, 99 / 6 / 98 / 42, 99 / 77 / 68 / 42.
- **Same with learning rate 3e-5:** all twelve checkpoints 98-100.
- **Approach-speed penalty (variant W, 3e-4):** finals 100, 6, 54. Traced
  policies still arrive at 0.82-1.00 m/s.
- **Variant S warm start at 3e-5** (validation episodes): finals 91, 81, 88;
  all twelve checkpoints 78-91. Earlier finals at 3e-4 were 58, 18, 39;
  starting policy 80; NMPC 95.
- **Variant U warm start at 3e-5:** 0 of 100 for every seed, checkpoint and
  condition. Training success fell from 92-98 % near 160k steps to 0-2 % by
  400k in all three seeds.
- **NMPC given the true trailer length** on the mismatch sweep's episodes:
  93, 95, 99, 97 at 7, 8, 10, 11 m (0, 1, 64, 47 with the 9 m model; PPO 91,
  100, 99, 96). LQR with the true length: 52, 56, 49, 46.

Interpretation, at development level:

- The degradation of warm-started policies is an effect of continued
  training at the original learning rate; it does not need harder layouts,
  noise or the final-alignment hypothesis of Q-014 to explain it.
- The PPO advantage under a wrong trailer length was NMPC's wrong model.
  With the right length the two are level.
- Robust training on variant U fails in a different, systematic way.

Not established: which part of the warm start causes the degradation; any
tuning of the lower rate; whether a slow arrival helps; an untouched test
estimate for the variant-S policies (the test set is spent).

### Software checks

Added the optional approach-speed reward term (D-034) with a unit test.
644 tests pass (window test excluded); lint, format and type checks clean.

## 2026-12-05 — Final policy selection and second test set (03172bc plus one scenario file)

Package `20261205-1837_comparison_maneuver-final-test`; no training. Successes of 100, 2D, deterministic.

- **Candidates on held-out P (seed 820000):** low-rate S finals 100, 100,
  100; D-030 pick 99. With S validation 91, 81, 88 and 91, the rule of D-035
  selects low-rate seed 0.
- **Second S test set (seed 860000, run once):** NMPC 92 (85.0-95.9),
  selected PPO 93 (86.3-96.6), LQR 30. Discordant NMPC / PPO episodes 2 / 3.
  Other PPO candidates: D-030 pick 95, low-rate seeds 1 and 2 at 86 and 87,
  Q policy 82.
- **Held-out P layouts, new starts (seed 870000):** NMPC 99, selected PPO
  100, LQR 57.

Interpretation: the selected policy is level with NMPC on new hard layouts
and on the easy ones; the two sibling seeds are 5-6 points below NMPC, so
this is a selected policy and not the expected outcome of one training run.
The Q policy drops to 82 on the hard layouts, as on validation (80).

## 2026-12-08 — Feature ladder (adc09dc plus uncommitted scenario files and UI changes)

Package `20261208-1410_comparison_maneuver-feature-ladder`. Twelve PPO runs (rungs B0, B0r, B1, B2; seeds 0-2;
2,000,000 steps each, about 25-29 minutes per run), then validation and one
test. Successes of 100, 2D, deterministic.

- **Validation (seed 890000, seeds 0 / 1 / 2):** B0 0 / 0 / 0; B0r
  85 / 87 / 100; B1 90 / 98 / 87; B2 98 / 98 / 63.
- **Test (seed 900000; open yard / obstacle layouts / hard layouts):**
  NMPC B0 70 / 70 / 13, B1 99 / 92 / 48, B2 97 / 96 / 94; LQR B0
  62 / 54 / 6, B1 55 / 50 / 6, B2 43 / 40 / 40; PPO B0 0 / 0 / 0, B0r
  100 / 94 / 39, B1 98 / 92 / 30, B2 98 / 96 / 61, B3 100 / 99 / 84, B4
  100 / 99 / 94.

Interpretation: the original yard reward did not train at all (every
episode a jackknife); the redesigned reward alone makes fixed-speed PPO work
in the open yard. The speed action raises NMPC from 70 to 99 but not PPO's
success, only its speed. Planned routes matter on hard layouts, and PPO
needs obstacle and hard-layout training to reach NMPC there. One selected
seed per rung, so adjacent PPO rungs that differ by a few points are not
separated; see the package notes.

### Software checks

UI audit fixes (obstacles and exact routes shown during tests, building
drawn behind the rear wall, one step limit for every tested method, clearer
refusals for mismatched models) and bundle titles with stored results.
650 tests pass (window test excluded); lint, format and type checks clean.
The 3D renderer change for per-episode layouts was not exercised.

## 2026-12-09 — Exploratory B4 route and obstacle replays

The editable scenarios in `configs/scenarios/b4_probes/` keep the full-size
vehicle, variant-S task, and frozen B4 checkpoint (policy SHA-256 prefix
`4ea4fa5459d105833`). Each is a single deterministic 2D replay at seed
500000. Reproduce with `reports/maneuver_demo/record_methods.py`, the
selected bundle, the scenario YAML, seed 500000, a fresh output directory,
and arguments `ppo 2d`.

- Predefined reverse-only paths without obstacles: verified exact reflected
  start poses and path points within numerical tolerance for each pair.
  B4 docked in 486/487 steps on the 18 m radius 30-degree arcs, 443/444
  steps on the 9 m radius 30-degree arcs, and 559/562 steps on the 12 m
  radius quarter arcs (positive/negative dock-local lateral sign).
  On the 30-degree pairs, mean absolute lateral tracking error was
  about 0.073 m wide and 0.125/0.140 m tight. Tightening the arc moves its
  start to keep the straight-leg join fixed. Maneuver NMPC docked on all six.
- Hybrid A* with the same straight start: the open yard docked in 516
  steps. The centered container triggered a planner fallback, then PPO
  collided in 263 steps. Maneuver NMPC also collided on that fallback.
- The adapted 90-degree obstacle layout (`planner_detour`) produced
  a route with three direction changes. B4 docked in 845 steps.
- The two mirrored `curve_gentle` S-curve probes change curvature sign
  and start 12 m off the dock centerline with both bodies aligned to the
  dock axis. B4 hit the trailer rear wall contact in 466/465 steps
  (positive/negative). Maneuver NMPC stalled at 915 steps on both sides.
  This pair exposes a failure on this reference and terminal approach,
  without isolating a PPO-specific limitation.

These hand-designed visual probes provide examples of path tracking and
planner-dependent failure. They do not estimate success rates, a curvature
limit, or safety. Videos are local ignored artifacts under
`artifacts/b4-probes.kO6yG8/`.

## 2026-12-09 — Submission checkpoint replay audit

`20261209-1636_submission_gymnasium-replays` used the frozen case list
prepared under `20261209-1636_submission_mujoco-replays`. Gymnasium recorded
51 controller replays on 26 cases, with 39 docks and no recording errors.
Compact NMPC docked 10/10 and the selected compact PPO docked 7/10. Both
methods failed on the two full-size S-curve probes (B4 collision, NMPC
timeout). The archived two-seed noise examples illustrate the existing
100-trial variant-Q study. Pairing and counts were checked from the saved
episode fingerprints. No PPO training was run for this audit.

The three MuJoCo angles show one B4 detour in the existing scene. The final
batch awaits a revised service-center scene and camera approval. The
checkpoint catalog includes six yard ladder rungs and five compact bundles.
The compact mixed straight/30° signed-speed checkpoint is awaiting import.

## 2026-12-09 — Compact reverse-speed follow-up

The completed signed-speed pilot
`20261209-1605_ppo_compact-signed-speed-mixed-v1` docked on 10/100 straight
and 0/100 two-sided 30° starts. All 190 timeouts included forward motion.
The ten docks had no recorded forward motion. This association motivated a
reverse-only follow-up. Preflight verified that the new action maps to a
target range of −0.20 to 0 m/s, matches fixed reverse at −0.20 m/s, and
reuses all 200 frozen evaluation cases from the signed-speed pilot. The
new mixed-route run is configured in
`configs/training/ppo_compact_variable_reverse_mixed_v1.yaml`.
Training and the held-out outcome of the reverse-only policy are pending.

The presentation's shared-yard comparison uses B0r as Policy 1 and variant-Q
(B3) as Policy 2. The archived nominal rows share physical starts and
layouts across the selected PPO checkpoints and NMPC; Policy 1 uses the
entry reference. Policy 2 is also the checkpoint in the archived paired
noise sweep and in the presentation's seed-500000 obstacle replay. See
`reports/presentation/data/yard_deck_figure_sources.csv` for slide assets.

### Full-size presentation table cross-check

Recomputed the nine B0r/B3/maneuver-NMPC cells from
`20261208-1410_comparison_maneuver-feature-ladder/episodes_test.csv`; the
counts and success-only mean times match the presentation. All three
controllers share the logged starts and obstacle assignments within each
condition. The obstacle condition sampled four layouts, matching the four
entries in `yard_maneuver_heldout_p_v1.yaml`. The archived manifest's
24-layout description conflicts with both the scenario and the episode
file. The hard condition sampled all 12 wide-start layouts.
Replayed all three open-yard maneuver-NMPC misses (900000, 900023, 900031)
with the current scenario and versioned controller configuration. All
reproduced their archived terminal step count, stall flag and final
docking errors, with zero reported solver failures. The regenerated
episode identifiers differ from the archived fingerprints. Presentation
audit outputs are `reports/presentation/data/yard_policy_audit.csv` and
`reports/presentation/data/yard_open_nmpc_stall_audit.csv`.

## 2026-12-09 — Policy 2 quarter-arc paired replay

`20261209-2251_ppo_policy2_quarter_arc_transfer` evaluated the unchanged
variant-Q/B3 policy on the existing full-size original-side 12 m quarter
arc at seed 500000, with the same episode fingerprint in both simulators.
Gymnasium docked in 55.4 s (554 steps) and MuJoCo docked in 58.4 s
(584 steps). Both logged zero forward travel. Four verified media files
are in `reports/presentation/media/policy2_quarter_arc/`. This is one
frozen visual replay condition per backend.

`20261209-2300_ppo_policy1_quarter_arc_transfer` used the unchanged B0r
fixed-reverse policy on the same physical start and route as the Policy 2
quarter-arc test. Policy 1 docked in Gymnasium (1104 steps, 110.4 s) and
MuJoCo (1145 steps, 114.5 s). Both logs show zero forward travel. The
route and starting state were checked against the saved Policy 2 episode
before evaluation. The controller interfaces differ in the scenario metadata.

`20261209-2310_comparison_mujoco_noise_slide_pair` replayed the two
slide examples at the same frozen seed (820000), level-5 Gaussian noise
and observer gain (0.1) in MuJoCo. NMPC stalled at 59.0 s and variant-Q PPO
collided at 52.0 s. The corresponding archived Gymnasium case stalled
with NMPC and docked with PPO. This paired demonstration covers one
episode; the plotted 100-trial noise results remain Gymnasium results.

`20261209-2319_ppo_noise_wall_diagnostic` reproduced the seed-820000
Policy 2 collision at 52.0 s. The shared classifier reported
`trailer:rear_wall`; the trailer footprint crossed the rear safety margin
at dock-local x = 0.15 m. MuJoCo's left physical wall also had contacts
during the baseline rollout. Disabling both side-wall contact masks with
all other checks active still produced a rear-wall safety collision,
at 44.2 s. Gymnasium passed the shared collision and containment checks
at 40.9 s. The diagnostic is confined to this seed.

The noisy MuJoCo presentation screen
`20261209-2325_comparison_mujoco_noise_demo_search` evaluated 16 archived
level-5 seeds conditional on 2D PPO success and NMPC failure. The first
successful PPO seed in ascending order was 820002. Its paired recording
`20261209-2326_comparison_mujoco_noise_docking_example` confirms a
collision-free Policy 2 dock at 70.8 s and an NMPC stall at 118.6 s, both
with the same episode fingerprint and observer. The screen and recorded
seed are illustrative and remain separate from the 100-trial 2D graph.

`20261209-2342_ppo_policy1_mirrored_quarter_arc` and
`20261209-2342_ppo_policy2_mirrored_quarter_arc` checked exact reflection of
the full-size original-side 90-degree starts and routes. Both policies
docked in both simulators. Policy 1 took 110.4 s and 114.7 s, and Policy 2
took 56.0 s and 59.0 s in Gymnasium and MuJoCo, respectively. Policy 2
also had lower cross-track mean absolute error in both paired replays.
All four 4x recordings and GIF conversions were verified.

### Live viewer stall diagnosis, 2026-12-10

A local MuJoCo check used Policy 2 (`ladder_b3_obstacle_training`), seed
500000, exact state, the `planner_detour_v1` obstacles, and a placed trailer
tail at (46.5, 12.0) m with yaw 90° and zero articulation. Hybrid A* returned
66.2 m reverse and 19.1 m forward with three direction changes. Policy 2
commanded nearly zero speed 0.72 m before the first direction change, outside
the task's 0.50 m switch tolerance, and stalled after 28.6 simulated seconds.
The action and MuJoCo position traces were identical over all 286 steps with
and without tracking-chart sampling. The fixed original-side 90° reference
from the same start docked in 58.4 s with the obstacles present. This check
isolates the viewer telemetry and illustrates a single route-dependent stall.

The reference heading changed by 15.8° after 10.17 m of route progress,
at the join between the straight start connector and the searched path on
the first forward leg. Increasing the gear-change penalty alone returned the
same route. The interactive viewer now first limits the straight start join
to 0.5 trailer axle-to-hitch lengths instead of 1.5 and retries with the
standard settings if the shorter-join search fails. For this pose the new
route was 77.06 m with three direction changes and the largest within-leg
heading step fell to 6.68°. Policy 2 docked in 90.9 s. This is a viewer-only
planning change and the route-specific simulation check is exploratory.

### LTL terminal demonstration, 2026-12-10

`20261210-0735_service-center_mujoco-demo` records the full-size presentation
yard, including seven occupied doors, two staged trailers, and a selectable
target door. The exact-state Policy 2 replay docked at door 06 in 73.0 s on a
62.16 m Hybrid A* route with two direction changes. The active rig, controller
checkpoint and scoring bay use the existing maneuver task. The renderer adds
procedural terminal detail while the planner and MuJoCo share static obstacle
footprints. A contact probe distinguished physical from visual-only parked
trailers. The clip and stills are for demonstration and the original benchmark
results retain their existing scene definitions.

### Forty-door campus long routes, 2026-12-10

`20261210-0815_service-center-40_long-routes` records a 320 by 200 m yard
with 40 numbered doors on opposing terminal faces. An assigned door defines
the local frame used by planning and control. The new campus task preserves
the rig, scoring tolerances, action interfaces, and policy checkpoints while
allowing longer episodes. Exact-state replays docked at doors 10 and 30 on
143.1 m reverse-only routes. A 217.2 m route around the terminal from the east
apron to the west door required two direction changes. Policy 2 docked in
233.1 s and B4 in 235.5 s. These demonstrations are scoped to the configured
starts and static occupancy.

### Selected high-noise long-route replay, 2026-12-10

`20261210-0833_campus_high-noise-paired-demo` captures the same 217.2 m campus
route to Door 30 with Policy 2 and maneuver NMPC under the L5 Gaussian pose
noise setting (0.40 m position and 2 degrees on heading and hitch) and shared
observer gain 0.1. At seed 820001, Policy 2 docked at 234.1 s and NMPC stalled
at 394.8 s, with its trailer tail 7.49 m from the target. The ordered screening
log includes a Policy 2 collision at seed 820000. This is a selected
demonstration with frozen conditions, not a statistical comparison.

## 2026-12-10 — Final course report evidence audit

The final report uses the feature-ladder 2D test, the independent seed bank
for the measurement-noise sweep, and selected MuJoCo demonstrations.
The matched-start nominal table and noise curves were recalculated from the
archived per-episode CSVs. The PPO bundles and the full-size NMPC setup
were exercised through the report replay command. The first open-yard
Policy 1 trial and the first L5 trial for each of Policy 2 and NMPC matched
the archived termination and control-step counts (593, 409, and 870).
The 100-trial cells in the report use the original episode archives.

## 2026-12-10 — Expanded final report

The expanded final manuscript restores the Phase 1 plant parity and perturbed
straight controller acceptance results and the Phase 2 PPO training,
checkpoint, reward and simulator-transfer experiments. The report includes
the original graphics extracted from slides 4, 8, 12 and 13 of the final
presentation. The reproduction guide maps the added tables and figures to
historical evidence and run manifests. The submitted results are unchanged.

## Experimental manuscript revision

The active manuscript focuses on the full-size test suites and selected
MuJoCo replays. The historical archive indexes compact-development results
and earlier submission files. All new quantitative findings are derived
from archived trial rows. The paired analysis verifies matching starts
and reports 20,000-resample percentile intervals and time differences on
jointly successful starts. No checkpoint or archived trial changed.

## 2026-12-10 — Submission packaging on merged main

No new experiment. After pull requests 10 and 11 were merged, the repository
and report were arranged against the course submission guidelines.

- Report (`paper/sections/final_report.tex`, mirrored to the Overleaf copy
  and ZIP under `reports/final/`): added objectives, scope and significance
  to the Introduction; added a table of algorithms considered with the
  reason each was or was not used; rewrote the code-submission block with
  the canonical repository URL, the tag `v1.0-final-report`, setup steps,
  seeds and weight locations; added limitations and future work to the
  Conclusion.
- Repository: added `requirements.txt` (the pins formerly in
  `requirements-report.txt`, which now includes it); restructured the top of
  `README.md` into a submission table and numbered reproduction steps;
  replaced the outdated status list; restored `scripts/evaluate_ladder.py`.
- Checked: `reproduce_final_report.py figures` reprints the archived counts
  (hard layouts 39 / 84 / 94; noise 70 versus 18); a one-episode
  `evaluate` run and a one-episode ladder run complete on Windows with
  Python 3.12; citation and reference check passes.
- Compiled: the report builds with pdfLaTeX (MiKTeX 25.12) from the Overleaf
  copy to 9 pages with no undefined citations or references and no overfull
  boxes; `reports/final/group20-final-report.pdf` was rebuilt from it. The final
  report, Overleaf copy and ZIP were moved from `reports/phase2/` to
  `reports/final/`; `reports/phase2/` keeps only the Phase 2 progress archive.
- Not done: the tag does not exist until it is created on the final commit.
  The study PDFs in `research/papers/` were untracked and ignored (local
  copies kept); earlier commits still contain them. The reasons in the
  algorithm table are worded by one author and need both authors' review.

## 2026-12-11 — Reconcile submission packaging with the revised manuscript

No new experiment. The revised experimental manuscript (pull request 13)
was merged into the packaging branch. Its layout is kept: the submitted
report is `reports/final/final-submission.pdf` with the Overleaf copy in
`reports/final/overleaf/`, and the earlier cumulative report is under
`reports/archive/phase-history/`. The packaging edits made to the earlier
report text are superseded by the revised manuscript, which has its own
algorithm table and limitations. Two things were added to the revised
manuscript: the availability section is titled Contribution and lists the
changes made on top of the libraries, and a code-submission block gives the
repository URL, the tag and numbered setup and reproduction steps. The PDF
was rebuilt with pdfLaTeX (7 pages, no undefined references, no overfull
boxes) and the Overleaf copy and ZIP match `paper/`.

