# Notes

Robustness sweeps on the held-out variant-P episodes (100 per case, seed
820000, 2D, deterministic). Methods: maneuver NMPC (speed weight 600),
maneuver LQR, and the shipped variant-Q PPO policy
(`20261204-1235_ppo_yardman8-q-s0`, final checkpoint). None of the three was
trained or tuned with noise or a wrong trailer length. The PPO policy is the
best of its campaign's seeds; these sweeps say nothing about a typical seed.

Within a condition every method replays the same 100 resolved episodes. The
noise generator is seeded with the episode seed, so on one episode every
method draws the same noise sequence by step index. Across trailer-length
conditions the episode seeds match but the start poses and routes do not
(see below).

## Sensor noise (`noise_raw`, `noise_filtered`, `noise_filter_pilot`)

Zero-mean Gaussian noise is added every control step to the measured tractor
position, tractor heading and articulation angle (D-032). Speed, rates and
steering angle are exact. Events and metrics use the true state.

| Level | Position | Heading and articulation |
|---|---|---|
| L1 | 0.02 m | 0.1 deg |
| L2 | 0.05 m | 0.25 deg |
| L3 | 0.10 m | 0.5 deg |
| L4 | 0.20 m | 1.0 deg |
| L5 | 0.40 m | 2.0 deg |

Successes of 100:

| | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| NMPC, raw measurement | 99 | 97 | 74 | 2 | 0 | 0 |
| NMPC, observer gain 0.1 | - | 99 | 98 | 98 | 70 | 18 |
| PPO, raw | 100 | 100 | 100 | 100 | 94 | 45 |
| PPO, observer | - | 100 | 100 | 100 | 99 | 70 |
| LQR, raw | 49 | 46 | 42 | 33 | 0 | 0 |
| LQR, observer | - | 50 | 49 | 49 | 44 | 23 |

- The observer is a fixed-gain blend of a kinematic prediction and the new
  measurement, applied before any method sees the state. Its gain was chosen
  for NMPC on 30 separate episodes at L3 (seed 830000): gains 0.1 / 0.2 / 0.4
  gave 28 / 25 / 20. Only three gains were tried; lower gains were not.
- **The raw-measurement NMPC row is a diagnostic, not a fair comparison.**
  Deployed model-based reversing runs behind an estimator. The observer rows
  are the comparison; the observer is simple and tuned on three values, so a
  proper EKF or moving-horizon estimator may do better.
- With the observer, NMPC and PPO are level up to L3 (98 against 100; PPO
  wins the 2 discordant episodes). At L4 PPO succeeds on 30 episodes NMPC
  fails and NMPC on 1 PPO fails; at L5, 59 against 7.
- Raw NMPC at L1-L3 fails by time limit (3, 26 and 95 episodes, with 0, 0
  and 2 collisions), stalled close to the end of the route. Its
  steering-rate RMS is 0.11 without noise and 0.19-0.25 at every noise
  level. Successful runs end 9 cm (L2, 74 runs) and 15 cm (L3, 2 runs)
  off-line on average against 0.002 cm without noise. At L4 and L5 it
  mostly collides or jackknifes (40 and 59 collisions, 3 and 36
  jackknifes).
- The only sourced magnitude is articulation-angle accuracy of about
  0.1-0.7 deg (Suzuki et al. 2021, dump truck, abstract only). Position and
  heading levels are not sourced. L4 and L5 are beyond that figure.
- White noise only: no bias, latency or dropout.

## Trailer-length mismatch (`trailer_mismatch`)

The plant's hitch-to-axle length is changed while NMPC and LQR keep the
scenario file's 9 m as their model. The harness applies the changed length
before resolving episodes, so start poses and routes are generated for the
true length: only the controllers' internal model is wrong. The rows are
therefore different episode sets with the same seeds; methods are paired
within a row, not across rows.

| Plant length | NMPC | PPO | LQR |
|---|---|---|---|
| 7 m | 0 | 91 | 33 |
| 8 m | 1 | 100 | 47 |
| 9 m (nominal, from `noise_raw` L0) | 99 | 100 | 49 |
| 10 m | 64 | 99 | 54 |
| 11 m | 47 | 96 | 59 |

- **This is partly an information asymmetry.** NMPC reconstructs the trailer
  rear position from tractor pose, articulation and the believed length. The
  PPO observation is built by the environment from the true geometry, so PPO
  is told where the trailer rear really is. A fair version gives NMPC the
  measured rear position or an online length estimate; that was not run.
- A first launch failed on a harness error and produced no result
  (`runs/improve1/robust/mismatch-failed-attempt.log`).

## Matched cruise speed (`matched_speed`)

NMPC with its cruise fraction raised from the shipped 0.6: 0.8 gives 100/100
in 62.8 s mean; 1.0 gives 100/100 in 51.9 s. PPO takes 52.1 s; NMPC at 0.6
takes 81.9 s. On this episode set the PPO time advantage is the hand-set
cruise fraction. The matched-speed run was not repeated on variant S, where
NMPC takes 115 s against 74 s for PPO on the test set. NMPC at full cruise was also the most successful NMPC
setting here (100 against 99), on one episode set.

## Online compute (`noise_raw`, L0)

Mean per-step policy time: NMPC 29 ms (largest per-episode mean 36 ms), PPO
0.24 ms, LQR 0.06 ms, against a 100 ms control period. Per-episode means on a
machine running other jobs; no per-step tail was recorded.

## Speed at the moment of success (`final_speed.txt`)

Success is credited on entering the tolerance box; no method has to stop.
PPO crosses it at 1.00 m/s in all 30 traced episodes (mean lateral error
6.3 cm); NMPC at 0.48 m/s (8 episodes) and LQR at 0.54 m/s (3 successes of
8), both under 1 mm lateral.

## PPO trained for robustness (`robust_trained_ppo`, variant U)

Variant U: Q layouts, trailer length drawn from 7-11 m, noise at L3. Three
seeds warm-started from the Q policy, 1.5M steps, old settings. Scored at
100k steps and at the end. The two checkpoints were named in the scoring
script before any was scored; nothing tracked proves that. SHA-256 of the
100k checkpoints (finals are in `training_runs.csv`):

  - seed 0: `952a0f52385671d15e66f1d3c8af6727fc7cfd331ca8f89f083060fce5d44e3a`
  - seed 1: `04bdef37f7a112541e20e7e0ca154b373fd2d19dab9b64dd48cf09484e89ac25`
  - seed 2: `ac1a0279de925008b5c76f7794e98beb0d70406053f17f79693930cdb618d592`

| Checkpoint | Nominal | Noise L4 (raw) | Trailer 7 m |
|---|---|---|---|
| Q policy (not robust-trained) | 100 | 94 | 91 |
| U seed 0, 100k / final | 47 / 23 | 22 / 44 | 22 / 4 |
| U seed 1, 100k / final | 99 / 0 | 84 / 0 | 86 / 0 |
| U seed 2, 100k / final | 100 / 1 | 97 / 2 | 98 / 4 |

**Continued training on variant U ended with worse policies than it started
from.** One 100k checkpoint is slightly above the starting policy (97 and 98
against 94 and 91); the other two are below; final checkpoints score 0-4
for seeds 1 and 2 and 23, 44 and 4 for seed 0. There is no control arm that
continues the Q policy without noise or length randomization, and warm
starts on variant S degraded in the same way, so the degradation cannot be
attributed to the randomization. Of 822 final-checkpoint failures, 636 are
collisions near the dock, 57 collisions on the route, 100 time limits and
29 jackknifes; seed 1 with the 7 m trailer does not reach the dock at all.

## PPO without a planner route (`planner_free_ppo`, variant V)

Variant V: observation without route information (`goal_only`), eight
clearance rays, Q layouts. Three seeds from scratch, 3M steps, old settings:
0 of 100 for every seed; 89-98 episodes end stalled. Training success over
the last 200 episodes and in the final 50-episode evaluation was 0 %. **Negative result under this budget and reward**; it does not
show the task is unlearnable without a route.

## Validity

- The sweeps ran before the third audit pass. Its fixes concern the MuJoCo
  backend, range readings under noise, the fixed-speed NMPC and a seed guard;
  none is on the path of these 2D runs (variant P has no range readings and
  variant V has no noise).
- Development evidence. The held-out P episodes were used earlier to choose
  the shipped preset, and the levels and conditions here were chosen while
  looking at results.
