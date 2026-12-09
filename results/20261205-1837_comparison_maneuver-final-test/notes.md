# Notes

Selection of one PPO policy for the maneuver task and a single run on a new
test set. 2D, deterministic, 100 episodes per case. No training was done.

## Selection (`candidates_heldout_p`, `frozen_choice.txt`)

Five candidates, all descended from the one variant-Q policy. Successes of
100 on variant-S validation (seed 810000, from earlier packages) and on
held-out P (seed 820000; the three low-rate policies and the earlier pick
were scored here, the Q policy earlier):

| Candidate | S validation | Held-out P |
|---|---|---|
| Q final (shipped preset) | 80 | 100 |
| Warm start seed 1 at 1.2M steps (pick of D-030) | 91 | 99 |
| **Low-rate warm start seed 0, final** | **91** | **100** |
| Low-rate warm start seed 1, final | 81 | 100 |
| Low-rate warm start seed 2, final | 88 | 100 |

Rule: highest S validation; ties by held-out P; then a final checkpoint over
an intermediate one. The rule was written down after the held-out P scores
were seen and before any test run; the tie-break decided the choice by one
episode. `frozen_choice.txt` holds the choice and the checksums of the
policies and the test scenario file, written before the test.

A first launch of the held-out P scoring failed on a harness quoting error
and produced no result (`runs/improve1/final/failed/`).

## Second variant-S test set (`test2_s`)

`yard_maneuver_test2_s_v1`: 12 new layouts from the generator and acceptance
rule of the first test set with a new seed (31004), disjoint from every
other scenario file; episode seed 860000. Run once. Every method replayed
the same 100 resolved episodes (fingerprints equal).

| Method | Successes | Wilson 95 % | Failures | Mean time of successes |
|---|---|---|---|---|
| NMPC | 92 | 85.0-95.9 | 4 time limit, 4 jackknife | 115.6 s |
| **Selected PPO** | **93** | 86.3-96.6 | 6 time limit, 1 jackknife | 73.2 s |
| LQR | 30 | 21.9-39.6 | 66 jackknife, 4 collision | 115.4 s |
| PPO, earlier pick (warm s1 at 1.2M) | 95 | 88.8-97.9 | 4 time limit, 1 jackknife | 74.1 s |
| PPO, low-rate s1 final | 86 | 77.9-91.5 | 7 time limit, 7 jackknife | 73.4 s |
| PPO, low-rate s2 final | 87 | 79.0-92.2 | 5 time limit, 8 jackknife | 72.6 s |
| PPO, Q final (not trained on S) | 82 | 73.3-88.3 | 15 time limit, 3 jackknife | 72.0 s |

- Selected PPO and NMPC disagree on 5 episodes (NMPC only 2, PPO only 3).
  That is no evidence of a difference in either direction.
- The selected policy is one of three seeds of its arm. The other two finals
  score 86 and 87, with NMPC ahead on the discordant episodes 7 to 1 and 6
  to 1. A typical run of this recipe is therefore below NMPC; the selected
  one is level with it.
- The earlier pick scores two more than the selected policy. It lost the
  tie-break before the test and is not promoted afterwards.
- Mean lateral error of successful runs: selected PPO 0.9 cm, NMPC under
  0.01 cm. The other two low-rate finals end 8 and 17 cm off-line on average,
  inside the 20 cm tolerance.
- The time difference is the NMPC cruise fraction of 0.6 (see the
  matched-speed result of `20261205-0026_comparison_maneuver-robustness`);
  a matched-speed NMPC run was not made on these episodes.
- One episode had no planner route for any method (fallback path).

## Held-out P layouts with a new episode seed (`heldout_p_new_seed`)

Same layouts as the development set, new starts (seed 870000). NMPC and LQR
read the variant-L scenario file and PPO the variant-P file; start poses,
layouts and routes are identical (checked field by field on ten episodes),
the fingerprints differ only through the task file.

NMPC 99, selected PPO 100, other PPO candidates 98-99, LQR 57. These layouts
were used throughout development, so only the starts are new.

## Validity

- The second test set is now spent. Any further choice made after looking
  at these numbers needs another one.
- One test set of 12 layouts and 100 episodes; intervals are about plus or
  minus 6 points.
- All PPO candidates share one starting policy.
- Development of every method saw the layout generator's family of layouts;
  the test measures new layouts of that family, not a different yard.
