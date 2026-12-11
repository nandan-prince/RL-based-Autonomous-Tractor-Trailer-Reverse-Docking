# Shipped policies

`yard_maneuver_ppo_selected.dockpolicy.zip` is the PPO policy selected for
the maneuver task (decision D-035 in `research/decisions.md`). It is a
portable bundle: the policy weights together with the scenario it was
trained on (variant S training layouts) and its training settings.

- **Origin.** Final checkpoint of experiment
  `20261205-1224_ppo_yardman13lr-s-s0`: the variant-Q policy
  (`20261204-1235_ppo_yardman8-q-s0`, preset *Yard maneuver PPO
  (generalizing)*) continued for 2,000,000 steps on the variant-S training
  layouts at learning rate 3e-5, seed 0 (preset *Yard maneuver PPO (hard
  layouts, fine-tune)*).
- **Checksums (SHA-256).** Policy inside the bundle:
  `4ea4fa5459d10583365ee6f1b9e511d72debae2459e39c896104fb7cf58365b2`. Bundle file: `ecc3412a28094a89c744634d3acde27a23a8197deeb7326a34974d3c80dd6e27`
  (re-exported 2026-12-08 to store a title and test results; same policy).
- **Recorded results** (2D, deterministic, successes of 100; package
  `results/20261205-1837_comparison_maneuver-final-test`): 93 on the second
  variant-S test set (NMPC 92, LQR 30), 100 on the variant-P layouts with new
  starts (NMPC 99), 91 on variant-S validation. It is the selected one of
  three seeds; the other two scored 86 and 87 on the test set.

Use it from the control UI with **Models & Evaluate > Open portable model**
(the dialog opens in this folder), or from the command line:

```bash
python -m trailer_docking.training.cli test --bundle models/yard_maneuver_ppo_selected.dockpolicy.zip --episodes 20
```

The bundle's own scenario is the training layout set. To score on other
layouts, pass a scenario file together with the bundle's policy as the
experiment packages describe.

## Feature ladder

One bundle per rung of the feature ladder (decision D-036, package
`results/20261208-1410_comparison_maneuver-feature-ladder`). Each holds the policy, its training scenario and settings,
and its test results, which the control UI shows when the bundle is
selected under **Models & Evaluate**. Results are successes of 100 on the
open yard / obstacle layouts / hard layouts (2D, seed 900000).

| Bundle | Rung | Results | Training run | Policy SHA-256 (first 16) |
|---|---|---|---|---|
| `ladder_b0_fixed_speed_original_reward.dockpolicy.zip` | B0 fixed speed, original reward (did not learn) | 0 / 0 / 0 | `20261208-1410_ppo_yardman14-b0-s0-run-1-of-1` | `0a712cc724dbfd69` |
| `ladder_b0r_fixed_speed_new_reward.dockpolicy.zip` | B0r fixed speed, redesigned reward | 100 / 94 / 39 | `20261208-1458_ppo_yardman14-b0r-s2-run-1-of-1` | `07c1e00c1d4bcb72` |
| `ladder_b1_speed_action.dockpolicy.zip` | B1 + speed action | 98 / 92 / 30 | `20261208-1410_ppo_yardman14-b1-s1-run-1-of-1` | `a5cac4630d7ad983` |
| `ladder_b2_planned_routes.dockpolicy.zip` | B2 + planned routes | 98 / 96 / 61 | `20261208-1410_ppo_yardman14-b2-s0-run-1-of-1` | `a1decb51bd6e5a35` |
| `ladder_b3_obstacle_training.dockpolicy.zip` | B3 + obstacle layouts in training (variant Q) | 100 / 99 / 84 | `20261204-1235_ppo_yardman8-q-s0-run-1-of-1` | `82debec4f193af33` |
| `yard_maneuver_ppo_selected.dockpolicy.zip` | B4 + hard layouts, low-rate fine-tune (selected policy) | 100 / 99 / 94 | `20261205-1224_ppo_yardman13lr-s-s0-run-1-of-1` | `4ea4fa5459d10583` |

B0 is kept as a record: it did not learn to dock. Rungs B0-B2 can be
retrained from the *Ladder* presets in `configs/training/presets/`.

## Submission checkpoint catalog

[`best_policies/catalog.yaml`](best_policies/catalog.yaml) records the
source, training scenario, action and observation sizes, and both bundle and
checkpoint SHA-256 digests for 11 local bundles. It includes five compact
checkpoints and all six full-size yard rungs. The compact mixed straight/30°
signed-speed checkpoint is pending import from the separate training machine.
NMPC is loaded from the versioned controller configurations listed for each
case.

The Gymnasium and planned MuJoCo replay packages share a frozen case list.
See the [Gymnasium replay notes](../results/20261209-1636_submission_gymnasium-replays/notes.md)
for outcomes and the [MuJoCo handoff](../results/20261209-1636_submission_mujoco-replays/notes.md)
for the yard-design work and camera previews.
