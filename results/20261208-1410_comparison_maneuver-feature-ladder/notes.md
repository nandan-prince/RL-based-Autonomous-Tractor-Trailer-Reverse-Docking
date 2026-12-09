# Feature ladder: what each departure from the proposal's setup changes

## Purpose

PR #10 adds several things the proposal did not have. This study holds the
full-size yard fixed, removes those additions, and puts them back one at a
time, scoring PPO, NMPC and LQR at every step on the same three test
conditions (same resolved start poses and obstacle layouts for every row).

## Rungs

| Rung | Adds | PPO policy |
|---|---|---|
| B0 | fixed reverse speed, steering-rate action, predefined `entry` path, original yard reward, no obstacles in training | trained here |
| B0r | redesigned (variant-P) reward | trained here |
| B1 | forward/reverse speed as a second action | trained here |
| B2 | hybrid A* planned routes | trained here |
| B3 | obstacle layouts in training | earlier variant-Q policy |
| B4 | hard layouts and wide starts, low-rate fine-tune of B3 | policy of D-035 |

Classical controllers have three configurations: fixed-speed on the entry
path (B0), maneuver on the entry path (B1), maneuver on planned routes (B2).
B0r, B3 and B4 change only PPO's reward or training, so they have no
separate classical row.

## Test results (seed 900000, run once, successes of 100)

| System | open yard | obstacle layouts | hard layouts |
|---|---|---|---|
| NMPC B0 | 70 | 70 | 13 |
| NMPC B1 | 99 | 92 | 48 |
| NMPC B2 | 97 | 96 | 94 |
| LQR B0 | 62 | 54 | 6 |
| LQR B1 | 55 | 50 | 6 |
| LQR B2 | 43 | 40 | 40 |
| PPO B0 | 0 | 0 | 0 |
| PPO B0r | 100 | 94 | 39 |
| PPO B1 | 98 | 92 | 30 |
| PPO B2 | 98 | 96 | 61 |
| PPO B3 | 100 | 99 | 84 |
| PPO B4 | 100 | 99 | 94 |

Wilson intervals, failure types, times and solver counts are in
`metrics.csv`; discordant episode counts are in `paired_test.csv`.

## Observations

- **Original reward (B0 to B0r).** With the original yard reward none of
  three seeds learned to dock: 0 of 100 on validation and test, every
  open-yard episode ending in a jackknife. With the redesigned reward and
  nothing else changed, the three seeds scored 85, 87 and 100 on validation.
- **Speed action (to B1).** NMPC gains in every condition (open 70 to 99,
  discordant 0 / 29). PPO does not gain in success: 100 to 98 in the open
  yard, and 39 to 30 on hard layouts (discordant 11 / 2 in favor of fixed
  speed). PPO B1 is about twice as fast among successes (37 s against 73 s
  in the open yard).
- **Planned routes (to B2).** Little change where the straight-in path is
  free; large gains on hard layouts (NMPC 48 to 94, PPO 30 to 61). LQR rises
  on hard layouts (6 to 40) but falls in the open yard (55 to 43).
- **Obstacle training (to B3) and hard-layout fine-tune (to B4).** PPO on
  hard layouts 61 to 84 to 94 (discordant 1 / 24 and 0 / 10), level with
  NMPC B2 at 94 (discordant 2 / 2).
- Among successes PPO B2-B4 take about 52-73 s against 82-115 s for NMPC.

## Caveats

- **One selected seed per rung.** Validation spread across seeds is large
  (B0r 85 / 87 / 100, B1 90 / 98 / 87, B2 98 / 98 / 63). Differences of a
  few points between adjacent PPO rungs are within that spread; the B0r
  against B1 result in particular compares two selected seeds.
- **B3 and B4 were not trained or selected in this study.** B3 is the
  variant-Q policy used throughout the earlier work; B4 was selected on
  variant-S validation (D-035). B4 has 2,000,000 more training steps than
  B3, so that step mixes hard layouts with extra training.
- **The hard condition reuses the layouts of the second variant-S test set**
  with new start poses (seed 900000). No policy was chosen using that set,
  but it is not a fresh layout draw.
- **B0 PPO is reported as it came out.** It was not tuned until it worked;
  three seeds at one hyperparameter setting is the whole evidence.
- **Step limits** follow the condition (1500, 1500, 2500), not the rung's
  own task file; B0's task file specifies 1200.
- The predefined path (`entry`) was chosen over `curve_gentle` on a
  20-episode pilot with classical controllers only (seed 880000: fixed-speed
  NMPC 16 against 12, maneuver NMPC 20 against 9).
- Maneuver NMPC and LQR constants remain unversioned in the controller
  file, as noted in earlier packages.
- Two NMPC solve failures in 900 test episodes; planner fallback in one
  episode per obstacle condition, shared by every planned-route row.
- Simulation only, 2D kinematic plant, ground-truth state.

## Recovering a rung

Each rung's PPO policy is a bundle in `models/` holding the weights, the
training scenario, the training settings and these test results; the four
rungs trained here also have a preset in `configs/training/presets/`.
