# Notes

Variant S (D-030): wide start headings (trailer yaw +/-1.6 rad), two to five
mid-yard obstacles, 2500-step limit, layouts split 24 train / 8 validation /
12 test. All episodes are 2D, deterministic, 100 per case, and every method
in a case replays the same resolved episodes.

## Protocol

1. Baselines on validation (seed 810000): maneuver NMPC, maneuver LQR, and the
   shipped variant-Q PPO policy without any further training ("zero-shot").
2. Five PPO training arms (`training_runs.csv`), every saved checkpoint that
   was scored is in `metrics.csv` under a `validation_*` source.
3. Frozen on validation before the test file was opened: the single
   checkpoint with the highest validation success over all arms
   ("ppo-selected": warm start, old settings, seed 1, 1.2M steps, 91/100); the
   final checkpoint of each of the three curriculum seeds, good or bad; the
   zero-shot policy; NMPC and LQR unchanged.
4. Test (seed 850000) run once on 2026-12-05. It must not be used for any
   further choice; a new test split is needed for later work.

## Checkpoint labels in `metrics.csv`

- `o<seed>`: `yardman9-s`, from scratch on S, settings of the earlier campaign
  (one environment, constant learning rate), 3M steps.
- `w<seed>`: `yardman9w-s`, warm start from the Q policy, old settings, 2M.
- `ns<seed>`: `yardman10-t`, from scratch on T (S plus a stall penalty of 50)
  with the D-031 settings, 3M.
- `nw<seed>`: `yardman10w-t`, warm start from the Q policy, D-031 settings, 2M.
- `nc<seed>`: `yardman10c-t`, D-031 settings, staged t1 (+/-0.4 rad, 1M) ->
  t2 (+/-1.0 rad, 1M) -> t (+/-1.6 rad, 1.5M), each stage warm-started from
  the one before; the label's step count is within the last stage.

## Results

Validation, successes of 100: NMPC 95, LQR 36, PPO zero-shot 80.

| Arm | Final checkpoint per seed | Best scored checkpoint per seed |
|---|---|---|
| scratch, old settings (5 seeds) | 0, 0, 0, 66, 0 | seed 3: 66 |
| warm, old settings (3) | 58, 18, 39 | 84, 91, 82 |
| scratch, D-031 settings (3) | 0, 0, 0 | not scored |
| warm, D-031 settings (3) | 23, 13, 0 | 67, 81, 87 |
| staged, D-031 settings (3) | 87, 8, 83 | 89, 8, 85 |

Test, successes of 100 (Wilson 95 % interval):

| Method | Successes | Interval | Failures |
|---|---|---|---|
| NMPC | 97 | 91.6-99.0 | 3 jackknife |
| PPO, validation-selected | 96 | 90.2-98.4 | 4 stalled |
| PPO staged seed 0 / 1 / 2 | 91 / 12 / 91 | | |
| PPO zero-shot | 88 | 80.2-93.0 | 9 stalled, 3 jackknife |
| LQR | 50 | 40.4-59.6 | 47 jackknife, 3 collision |

NMPC and the selected PPO policy disagree on five test episodes (3 to NMPC,
2 to PPO); the test does not separate them.

## Interpretation and caveats

- **The selected policy is the best of 146 scored checkpoints.** Its
  validation score (91) is biased upward by that selection; its test score is
  not, but it describes one checkpoint, not what a training run delivers.
  The honest per-run figure is the final-checkpoint column above.
- **The D-031 settings did not make training stable.** Scratch runs still
  ended at 0 and warm starts still fell to 0-23 at the end.
- **Staged training is the only arm with good final checkpoints (2 of 3
  seeds), but the mechanism is not established.** All three seeds had 0 %
  training success at the end of stage t1, and two of three still at the end
  of t2 (`training_runs.csv`). Each stage restarts the optimizer, the
  learning-rate schedule and the reward-normalization statistics, and the
  staged arm trained 3.5M steps against 3M. Any of these could matter; no
  control separates them.
- **Seeds are not fully independent in the D-031 arms.** Seeds 0, 1, 2 with
  eight environment copies seeded `seed + i` share most first-episode starts.
  Network initialisation differs. Later runs should space seeds by `n_envs`.
- **Collapsed checkpoints fail at the dock, not on the route.** In the 33
  scored warm-start checkpoints with 50 or more collisions, 2279 of 2337
  collisions (97.5 %) end 0.45-0.70 m past the docking point, at the rear
  wall; the other 58 are on the route. At contact 68 % are outside the
  0.20 m lateral or 3 degree heading tolerance and 32 % are inside both, so
  off-line arrival does not explain every miss. These counts come from the
  ignored per-episode validation files whose checksums are in
  `summary.json`.
  Eight-episode traces of collapsed checkpoints (seed 860000, not packaged)
  showed the trailer passing the docking point 0.22-0.28 m off-line. The
  proposed reading, that the policy drives through the success region at
  speed and nothing stops it there, is a hypothesis; see Q-014.
- NMPC and LQR settings were tuned on variant P/Q episodes only; nothing was
  tuned on S for them. The PPO zero-shot policy likewise never saw S.
- Maneuver time is confounded: NMPC and LQR follow a hand-set cruise of 0.6
  of the speed limit, PPO may use all of it (see the robustness package for
  the matched-speed run).
- Two of the 100 validation episodes run on a planner fallback route, for
  every method; the test episodes have none.
- Per-step policy time is a per-episode mean measured while other jobs were
  running on the machine.
- 2D kinematic plant only; perfect state information.
