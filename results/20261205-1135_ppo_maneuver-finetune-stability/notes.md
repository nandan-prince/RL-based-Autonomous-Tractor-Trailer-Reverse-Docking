# Notes

Two follow-ups to the hard-layout and robustness packages: why warm-started
PPO training destroys a working policy (open question Q-014), and the fair
version of the trailer-length sweep (Q-015). 2D, deterministic, 100 episodes
per case. Every PPO run warm-starts from the same policy, the shipped
variant-Q policy (`20261204-1235_ppo_yardman8-q-s0`, final checkpoint), with
one environment copy and seeds 0, 1, 2. The seeds therefore differ in start
poses and sampling but share one starting policy.

## Continued training on an unchanged task (`continued_training_nominal`)

The Q policy is trained for a further 1.5M steps and scored on the held-out
variant-P episodes (seed 820000). The four checkpoints were named in the
scoring script before any was scored. Successes of 100:

| Arm | Seed | 100k | 500k | 1M | Final |
|---|---|---|---|---|---|
| Control: same task, learning rate 3e-4 | 0 | 100 | 70 | 99 | 93 |
| | 1 | 99 | 6 | 98 | 42 |
| | 2 | 99 | 77 | 68 | 42 |
| Same task, learning rate 3e-5 | 0 | 99 | 100 | 100 | 100 |
| | 1 | 99 | 98 | 99 | 99 |
| | 2 | 99 | 99 | 98 | 99 |
| Approach-speed penalty (variant W), 3e-4 | 0 | 100 | 97 | 99 | 100 |
| | 1 | 98 | 96 | 32 | 6 |
| | 2 | 99 | 77 | 0 | 54 |

The starting policy scores 100 on these episodes.

- **Continuing to train at the original learning rate destroys the policy
  even when nothing about the task changes.** This is the control arm that
  the variant-S and variant-U warm starts lacked: their degradation needs no
  explanation from the harder layouts, the noise or the trailer lengths.
- **A ten times lower learning rate kept all twelve checkpoints at 98-100.**
  3e-5 is the only lower value tried and was chosen beforehand, not tuned.
  The warm start resets the optimizer and schedules; which of step size,
  optimizer reset or the untrained-for-this-policy value estimates matters
  was not separated.
- **The approach-speed penalty did not prevent the degradation** (finals
  100, 6, 54). It is also a weak test of the idea that a slower arrival
  helps: at weight 2.0 the policies still arrive fast. Over 30 traced
  episodes (`final_speed.txt`) the seed-0 final policy crosses the tolerance
  box at 1.00 m/s and the seed-1 500k checkpoint at 0.82 m/s, against an
  envelope floor of 0.3 m/s. Whether a slow arrival would help is still
  untested.
- Failure modes differ by checkpoint: collisions (93 of 94 failures for
  control seed 1 at 500k) and stalls (30 of 30 for control seed 0 at 500k).
  The single-cliff reading in Q-014 does not cover the stalls.

## Low learning rate on variant S (`low_rate_variant_s_validation`)

Same warm start on the hard layouts with learning rate 3e-5, 2M steps,
otherwise the settings of the earlier old-settings warm starts. Scored on the
variant-S validation episodes (seed 810000):

| Seed | 500k | 1M | 1.5M | Final |
|---|---|---|---|---|
| 0 | 82 | 84 | 88 | 91 |
| 1 | 88 | 89 | 82 | 81 |
| 2 | 78 | 81 | 86 | 88 |

References on the same episodes (package `20261204-1905`): starting policy
without retraining 80, earlier warm-start finals at 3e-4 58 / 18 / 39 with
best checkpoints 84 / 91 / 82, NMPC 95, LQR 36.

- **Final checkpoints are now usable without checkpoint selection**: 91, 81
  and 88 against 58, 18 and 39. All twelve scored checkpoints lie in 78-91.
- The gain over the starting policy is modest (80 to 81-91) and seed 1 ends
  where it started. No final reaches NMPC's 95.
- These validation episodes have been used for selection before, and the
  variant-S test episodes are spent, so there is no untouched estimate.

## Low learning rate on variant U (`low_rate_variant_u`)

Same warm start with trailer length drawn from 7-11 m and L3 measurement
noise, learning rate 3e-5, 1.5M steps. Scored at 500k and the end on the
held-out P episodes: nominal, noise L4, 7 m trailer.

**Every checkpoint scores 0 of 100 in every condition**, nearly all by
collision. Training success was 92-98 % at about 160k steps and 0-2 % by
400k in all three seeds, with returns near -345 from then on
(`training_runs.csv`, logs under the ignored `runs/improve1/approach`). For
seed 0 at nominal conditions the median final lateral error is 3.0 m: the
vehicle backs into the wall beside the bay.

- **Negative result: the low learning rate does not rescue robust training.**
  At 3e-4 the 100k checkpoints still scored 47 / 99 / 100 (package
  `20261205-0026`); at 3e-5 the policies had failed completely by 500k.
- All three seeds fail the same way at about the same time while the
  training return falls by 600. That looks systematic, not like the erratic
  degradation of the control arm. Cause not diagnosed; candidates are the
  noisy observation near the dock and the unobserved trailer length.

## NMPC and LQR given the true trailer length (`trailer_true_length`)

The mismatch sweep of package `20261205-0026` repeated with the controllers'
model set to the plant's length. The episodes are the same resolved episodes
as that sweep's rows (fingerprints match for all 400), so these rows pair
with its PPO rows.

| Plant length | NMPC, believes 9 m | NMPC, true length | PPO | LQR, believes 9 m | LQR, true length |
|---|---|---|---|---|---|
| 7 m | 0 | 93 | 91 | 33 | 52 |
| 8 m | 1 | 95 | 100 | 47 | 56 |
| 10 m | 64 | 99 | 99 | 54 | 49 |
| 11 m | 47 | 97 | 96 | 59 | 46 |

- **With the correct length NMPC is level with PPO at every length.**
  Discordant episodes (NMPC only / PPO only): 5/3, 0/5, 0/0, 2/1.
- The earlier gap was therefore the wrong model length, not harder episodes
  and not a general robustness advantage of the learned policy. It still
  shows that this NMPC is fragile to a 1-2 m length error, and that the PPO
  observation, which the environment builds from the true geometry, hides
  the length from the policy's point of view.
- "True length" is an upper bound on what an online length estimate could
  give; no estimator was built.
- LQR does not improve with the true length at 10 and 11 m (49 and 46
  against 54 and 59); its failures are mostly jackknifes at every length.

## Validity

- Development evidence. Both episode sets have been used for choices before.
- One starting policy, three seeds per arm, one lower learning rate.
- Run on a dirty tree (see manifest); the only code difference from commit
  `01fb7ed` is the approach-speed term, which is off outside variant W.
