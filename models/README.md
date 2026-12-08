# Shipped policy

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
  `4ea4fa5459d10583365ee6f1b9e511d72debae2459e39c896104fb7cf58365b2`. Bundle file: `0d88c60943505253714f085bd577eee09f3d22f575d2834bcb83948c29850cd5`.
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
