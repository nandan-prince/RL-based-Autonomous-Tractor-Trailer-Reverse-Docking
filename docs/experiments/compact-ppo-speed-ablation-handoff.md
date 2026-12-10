# Training handoff: one variable-reverse compact PPO policy

**For the agent on the training machine.** Train one variable-reverse policy,
monitor it through training and final evaluation, then return the result
package and presentation figures. Use the same final checkpoint to
evaluate both straight and mirrored 30° reverse docking.

## 1. Verify the checkout

Work from the repository root using Python 3.11 or later. Confirm these
files are present before launching:

- [Training entry point](../../src/trailer_docking/training/speed_ablation.py)
- [Single-policy configuration](../../configs/training/ppo_compact_variable_reverse_mixed_v1.yaml)
- [Straight scenario](../../configs/scenarios/speed_ablation_straight_v1.yaml)
- [Mirrored 30° scenario](../../configs/scenarios/speed_ablation_arc30_v1.yaml)
- [Shared Gymnasium task](../../configs/environments/gymnasium_open_arc_speed_ablation_v1.yaml)
- [Frozen held-out episodes](../../results/20261209-1605_ppo_compact-signed-speed-mixed-v1/resolved_episodes.yaml)

If any file is missing, get the checkout containing the study before doing
anything else. The study is CPU-based and runs in the 2D kinematic
simulator. It needs neither MuJoCo nor old checkpoints.

## 2. Keep the experiment fixed

| Setting | Study definition |
|---|---|
| Routes | Straight and mirrored 30° arc. Alternate route families by episode within one training run. |
| Actions | Steering rate plus target speed in [−0.20, 0.00] m/s |
| Initialization | From scratch, seed 0 |
| Training budget | 2 million requested steps total for one policy |
| Shared conditions | Compact rig, same observations and historical 30° Gaussian alignment/proximity reward, 2,000-step episode cap |
| Evaluation | One final checkpoint, replayed deterministically on 100 frozen straight starts and 100 frozen 30° starts |

Run **one training job**. The actual step count can round up to a full PPO
rollout. Keep the reward, action limits, budget, and seeds fixed. The
configuration contains a single variable-reverse training arm. The existing fixed-speed
results are historical context because their training protocols differ.
The previous signed-speed pilot used the same training settings and
allowed forward motion. Every held-out timeout included recorded forward
motion, which motivated this follow-up. Reuse its archived episodes to
preserve the exact start states and reference paths across machines.

The normalized speed output maps `-1` to −0.20 m/s, `0` to −0.10 m/s,
and `+1` to a stop. Steering retains its existing ±0.30 rad/s limit.

## 3. Run preflight, then launch

### macOS or Linux

```bash
# Reuse .venv if it is already set up for this checkout.
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,viz]'
.venv/bin/python -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml --check
```

Only launch if preflight exits successfully. It should report 100 preflight
resets for each route and confirm alternating route resets for one variable-reverse
policy. Preflight also checks full reverse, half reverse, and stop. The fixed-speed environment used internally to check command parity
is only a simulator check. Preflight does not train a policy.

```bash
experiment_id="$(date +%Y%m%d-%H%M)_ppo_compact-variable-reverse-mixed-v1"
printf '%s\n' "$experiment_id"
.venv/bin/python -u -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml \
  --experiment-id "$experiment_id"
```

### Windows PowerShell

```powershell
# Reuse .venv if it is already set up for this checkout.
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[train,viz]'
.\.venv\Scripts\python.exe -m trailer_docking.training.speed_ablation --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml --check
if ($LASTEXITCODE -ne 0) { throw "Speed-ablation preflight failed" }

$experimentId = "$(Get-Date -Format 'yyyyMMdd-HHmm')_ppo_compact-variable-reverse-mixed-v1"
Write-Output $experimentId
.\.venv\Scripts\python.exe -u -m trailer_docking.training.speed_ablation --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml --experiment-id $experimentId
```

Launch in a persistent terminal session on the training host. Report the
experiment ID and dashboard path as soon as the run starts. Keep the session
running through final evaluation and export.

## 4. Watch the run

Open `reports/presentation/<experiment-id>/live.html` on the training host.
The dashboard refreshes on a timer and gets new points after completed
episodes. Use terminal progress until the first episode ends. The plots
show return, docking success, cross-track and heading error, peak
articulation, and forward distance. For remote viewing, see the
[loopback HTTP and SSH tunnel instructions](../../scripts/README.md#watch-and-collect-the-figures).

If the job fails or is interrupted, report its experiment ID, last
completed condition, and first actionable error. Preserve that run’s
logs and checkpoints. Any restart requires a fresh ID. The runner does
not resume interrupted training.

## 5. Verify completion and return the files

Confirm `results/<experiment-id>/manifest.yaml` says `status: complete`,
lists **one** completed training run and one final checkpoint, and the
held-out metrics contain **200** episode rows (100 per route). Return these
paths together:

| Path | What to return |
|---|---|
| `reports/presentation/<experiment-id>/` | `mixed_learning_curves.png` and `.svg`, `heldout_success.png` and `.svg`, `heldout_by_seed.csv`, and `heldout_summary.json` |
| `results/<experiment-id>/` | Manifest, frozen episodes, training CSVs, held-out `metrics.csv`, and `summary.json` |
| `configs/experiments/<experiment-id>.yaml` | Reproducible experiment definition |
| `artifacts/<experiment-id>/` | Preserve trained checkpoints on the host. Record where they are available. |

In the handoff, report held-out docking counts by route, jackknifes,
timeouts, and confirm that all recorded forward distances and segment
counts are zero. If reporting maneuver time,
label it as time **among successful trials**. Keep rolling training success
separate from held-out success. When placing older fixed-speed curves next
to these curves, label the differences in training route mix, initialization,
and evaluation set. The side-by-side comparison is descriptive.
