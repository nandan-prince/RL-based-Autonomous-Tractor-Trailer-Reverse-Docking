# PPO docking videos for submission

## 90° quarter-circle comparison

Both clips use the final checkpoint from
`20261204-2326_ppo_arc90-full-rig-mirrored-run-1-of-1`. They show the
same 2D Gymnasium task and controller on opposite approaches.

| Clip | Validation seed | Simulated time | Outcome |
| --- | --- | --- | --- |
| [Original 90° approach](../../artifacts/20261204-2326_ppo_arc90-full-rig-mirrored-run-1-of-1/videos/arc90_original_seed200002_landscape_2d.mp4) | `200002` | 133.6 s | Full-rig dock |
| [Mirrored 90° approach](../../artifacts/20261204-2326_ppo_arc90-full-rig-mirrored-run-1-of-1/videos/arc90_mirrored_seed200016_landscape_2d.mp4) | `200016` | 146.9 s | Workspace exit after passing within 0.270 m of the target |

The mirrored clip was selected for its closest approach near the median
across the 20 mirrored validation starts. At its closest point, the trailer
tail was 0.27 m off the dock centerline, beyond the 0.10 m lateral tolerance.
The rig continued reversing and ended 2.26 m from the target. Both landscape clips use a
following close-up and a full-route view. The gold outline marks the bay,
the darker dashed outline marks the full-rig scoring area, and the green
cross marks the docking target. To regenerate them, use the commands below
with the quarter-circle run ID, `checkpoint=policy_final`, and the
corresponding seed. Add `--landscape` to the recorder command.
[Final evaluation](../../results/20261204-2326_ppo_arc90-full-rig-mirrored-campaign/evaluation_run1_2d.csv)

## 30° approach replays

These deterministic 2D Gymnasium replays show full-rig finishes on the
original and inverted 30° approaches. Each clip shows one selected
validation start. Use the checkpoint evaluation to report success rates.

| Clip | Training run and checkpoint | Validation seed | Simulated maneuver time |
| --- | --- | --- | --- |
| [Inverted 30° — primary submission clip](../../artifacts/20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1/videos/policy_240000_inverted_seed200003_2d.mp4) | `20261204-2111`, `policy_240000.zip` | `200003` | 79.3 s |
| [Original 30° — one-sided policy](../../artifacts/20261204-2024_ppo_arc30-full-rig-finish-run-1-of-1/replay_220000_seed100002_2d.mp4) | `20261204-2024`, `policy_220000.zip` | `100002` | 80.1 s |
| [Inverted 30° — alternate checkpoint](../../artifacts/20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1/videos/policy_460000_inverted_seed200003_2d.mp4) | `20261204-2111`, `policy_460000.zip` | `200003` | 79.3 s |

The inverted clips use the same start and route. The selected 240k checkpoint
achieved 19 trailer docks and 16 full-rig finishes on the 20 inverted
validation starts. The alternate 460k checkpoint achieved 16 and 9,
respectively. All three clips play at 3× simulation speed.
[Run configuration](../../results/20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1/manifest.yaml) ·
[Inverted checkpoint evaluation](../../results/20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1/checkpoint_review_inverted_2d.csv) ·
[Original-side evaluation of the selected 240k checkpoint](../../results/20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1/policy_240000_original_2d.csv)

The videos and checkpoint ZIPs are local files under the ignored
`artifacts/` directory. For submission, copy the selected MP4 and retain
the original checkpoint or portable bundle with it.

## Regenerate a clip

From the repository root, set the run, checkpoint, and seed from the table.
The run manifest supplies the exact scenario and episode limit used during
training. Use a fresh output name to preserve the original recording.

```bash
run=20261204-2111_ppo_arc30-full-rig-mirrored-run-1-of-1
checkpoint=policy_240000
seed=200003
bundle="artifacts/$run/${checkpoint}_submission.dockpolicy.zip"
video="artifacts/$run/videos/${checkpoint}_seed${seed}_submission_2d.mp4"

# Use the Python environment that contains the project's video dependencies.
python_bin="../../.venv/bin/python"
PYTHONPATH=src "$python_bin" -m trailer_docking.training.cli export \
  --policy "artifacts/$run/checkpoints/$checkpoint.zip" \
  --manifest "results/$run/manifest.yaml" --output "$bundle" &&
PYTHONPATH=src "$python_bin" reports/phase1/make_mujoco_replay_videos.py \
  --bundle "$bundle" --backend 2d --seed "$seed" --output "$video"
```

For the original-side clip use
`run=20261204-2024_ppo_arc30-full-rig-finish-run-1-of-1`,
`checkpoint=policy_220000`, and `seed=100002`. For the alternate inverted
clip keep the continuation run and seed and set `checkpoint=policy_460000`.

## Recorded MP4 checksums

| Clip | SHA-256 |
| --- | --- |
| Inverted 240k | `e2b31521967f714e8c728a21bfa99f312d8b4302b5b077ba4e309f8594fc0daa` |
| Original 220k | `cd718e3fec9b91405dad3040f421dade62a84b03ee4c43518f5215fdfa3db482` |
| Inverted 460k | `ec8128933802c0408b8ce96fb6d8eaf6466accc6a7d1e7c21bd9ffdb9ad0952d` |
| Original 90° | `d5c66dad7116ccd89c9e45f12a4fb21f3a61c35c05153cf36b52937f038bccbb` |
| Mirrored 90° | `cd263f3d0840a203162f6c6af99e724d8b72c1983669270c33956d3762ba4a35` |
