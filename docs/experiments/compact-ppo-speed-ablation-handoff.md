# Training handoff: compact PPO speed-control ablation

**For the agent on the training machine.** Run the existing experiment,
monitor it through training and final evaluation, then return the result
package and presentation figures. The experiment tests whether giving PPO
control over longitudinal speed changes docking performance on the same
compact task.

## 1. Verify the checkout

Work from the repository root using Python 3.11 or later. Confirm these
files are present before launching:

- [Training entry point](../../src/trailer_docking/training/speed_ablation.py)
- [Frozen study configuration](../../configs/training/ppo_compact_speed_ablation_v1.yaml)
- [Straight scenario](../../configs/scenarios/speed_ablation_straight_v1.yaml)
- [Mirrored 30° scenario](../../configs/scenarios/speed_ablation_arc30_v1.yaml)
- [Shared Gymnasium task](../../configs/environments/gymnasium_open_arc_speed_ablation_v1.yaml)

If any file is missing, get the checkout containing the study before doing
anything else. The study is CPU-based and runs in the 2D kinematic
simulator. It needs neither MuJoCo nor old checkpoints.

## 2. Keep the experiment fixed

| Setting | Study definition |
|---|---|
| Routes | Straight and mirrored 30° arc, trained separately |
| Control arm | Steering rate at a fixed reverse target of −0.20 m/s |
| Speed arm | Steering rate plus a signed target speed between −0.20 and +0.20 m/s |
| Initialization | Both arms start from random weights. No checkpoint loading. |
| Training | Seeds 0, 1, and 2 per route and arm, 2 million requested steps per policy |
| Shared conditions | Compact rig, route and start distribution within each route, observations, historical 30° Gaussian alignment/proximity reward, and 2,000-step episode cap |
| Evaluation | Deterministic final checkpoints on 100 frozen starts per route, shared by both arms and all three seeds |

The default matrix trains **12 policies** for about **24 million total
environment steps**. The actual per-policy step count can round up to a full
PPO rollout. Keep the default reward, action limits, budgets, training seeds,
and evaluation seeds for this experiment. The runner records its own
experiment ID, inputs, checkpoints, and results.

## 3. Run preflight, then launch

### macOS or Linux

```bash
# Reuse .venv if it is already set up for this checkout.
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,viz]'
.venv/bin/python -m trailer_docking.training.speed_ablation --check
```

Only launch if preflight exits successfully. It should report 100 paired
resets for each route and observation/reward parity at the baseline speed.
Preflight does not train.

```bash
experiment_id="$(date +%Y%m%d-%H%M)_ppo_compact-speed-ablation-v1"
printf '%s\n' "$experiment_id"
.venv/bin/python -u -m trailer_docking.training.speed_ablation \
  --experiment-id "$experiment_id"
```

### Windows PowerShell

```powershell
# Reuse .venv if it is already set up for this checkout.
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[train,viz]'
.\.venv\Scripts\python.exe -m trailer_docking.training.speed_ablation --check
if ($LASTEXITCODE -ne 0) { throw "Speed-ablation preflight failed" }

$experimentId = "$(Get-Date -Format 'yyyyMMdd-HHmm')_ppo_compact-speed-ablation-v1"
Write-Output $experimentId
.\.venv\Scripts\python.exe -u -m trailer_docking.training.speed_ablation --experiment-id $experimentId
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
all **12** runs completed, and the held-out metrics contain **1,200**
episode rows (100 per policy). Return these paths together:

| Path | What to return |
|---|---|
| `reports/presentation/<experiment-id>/` | Per-seed and combined learning curves, `heldout_success.png` and `.svg`, `heldout_by_seed.csv`, and `heldout_summary.json` |
| `results/<experiment-id>/` | Manifest, frozen episodes, training CSVs, held-out `metrics.csv`, and `summary.json` |
| `configs/experiments/<experiment-id>.yaml` | Reproducible experiment definition |
| `artifacts/<experiment-id>/` | Preserve trained checkpoints on the host. Record where they are available. |

In the handoff message, report held-out docking counts and paired wins/losses
by route and seed. Include jackknifes, timeouts, and whether the signed-speed
policy actually moved forward. If reporting maneuver time, label it as time
**among successful trials**. Keep rolling training success separate from
held-out success. Both arms have the same maximum reverse speed, so a
benefit here would come from how the policy uses speed authority, including
slowing, stopping, or pulling forward.
