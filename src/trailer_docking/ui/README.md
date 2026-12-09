# Training control UI

The desktop UI is an operator interface over the same scenario, training, and
evaluation APIs used by the CLI. It does not implement a separate simulator or
controller path.

## Start it

From the repository root:

```bash
.venv/bin/pip install -e '.[dev,mujoco,viz,train,control]'
.venv/bin/python -m trailer_docking.ui.app \
  --scenario configs/scenarios/curved_docking_mixed_v2.yaml
```

Use `--output-root PATH` to keep exploratory `results/` and `artifacts/` away
from the checkout. On macOS this application runs through ordinary Python;
`mjpython` is needed for the native interactive MuJoCo viewer, not the UI's
offscreen 3D panel.

Pass `--theme dark` or `--theme light`, or use the header button, to switch
the colour theme. The header also shows the loaded vehicle, planner, and
obstacle count and has a toggle for drawing the planned route.

## Presets, remembered settings, and obstacle layouts

The **Preset** selector on the Train tab loads a saved training set-up: the
whole scenario, the run settings including the **training seed**, the PPO
settings, the reward fields, and the evaluation episode count and seed.
**Save as…** writes the current form to `configs/training/presets/<name>.yaml`,
so a preset can be committed and shared. A preset records inputs only.

Two presets ship with the repository. **Yard maneuver PPO (hard layouts,
fine-tune)** is the second stage that produced the shipped policy
`models/yard_maneuver_ppo_selected.dockpolicy.zip`: it continues a first-stage
policy on harder layouts at learning rate 3e-5 and needs the app to be
opened with `--initial-policy`. Load the shipped policy itself with **Open
portable model…** on the Models & Evaluate tab; the dialog opens in
`models/`. The first stage is **Yard maneuver PPO (generalizing)**.
It loads the service-center yard maneuver scenario with twenty training
obstacle layouts and no range readings (variant Q) and fills in 2,000,000
timesteps, three independent runs from training seed 0, a 1500-step episode
limit, and the PPO settings recorded in `research/experiment_log.md`. Choose
it and press **Start training** to train from scratch. Of the three recorded
seeds one reached 98.5 % on held-out layouts, one about 75 %, and one did
not learn, so keep several runs.

The window also remembers the form and scenario it was closed with (and the
ones a training run was started with) in `~/.trailer_docking/last_session.yaml`
and restores them at the next start. Passing `--scenario` opens that scenario
instead. Set `TRAILER_DOCKING_STATE_DIR` to keep the file elsewhere.

On the scenario tab, the **Layout** selector under the obstacle list applies
one of the named layouts in `configs/obstacles/yard_layouts_v1.yaml` (ten for
the full-size yard) and draws it. Each layout is tagged `train` or `heldout`
according to its use in the maneuver reward study. Layouts are validated
against the loaded scenario; one that overlaps a start pose or the dock target
is refused with a message and nothing changes.

## Workflows

Pass `--initial-policy PATH/policy_final.zip` when opening the app to
warm-start training from a saved PPO policy. The run starts a new optimizer
and records the starting checkpoint path and checksum.
Use `--timesteps`, `--learning-rate`, and `--purpose` to prefill the live
training form for a controlled run. Review the settings before pressing Start.

### Train PPO

- **Run** selects the 2D or 3D plant, budget, seed, repetitions, episode limit,
  checkpoint interval, PyTorch device, and post-training evaluation.
- **PPO** exposes every optimizer/rollout argument passed to
  Stable-Baselines3. The engineering starting learning rate is `0.0003`.
- **Rewards** exposes the effective task coefficients. Version 2 includes
  trailer-tail distance improvement (`5.0`), a worsening multiplier (`2.0`),
  and heading improvement (`1.0`). These are unvalidated hypotheses.

Periodic and final raw checkpoints are written under
`artifacts/<run-id>/checkpoints/`. A completed campaign creates
`artifacts/<campaign-id>/policy_bundle.dockpolicy.zip`; **Save portable model**
copies that bundle to a selected destination. Stop is graceful and may take
until the current environment step returns.

For a live Gymnasium run, select **2D** in **Train PPO → Run** and
**Top-down** in the viewer. The training status panel scrolls to show the
evaluation summary and complete checkpoint and bundle paths. Check the
episode step limit against the chosen route before starting.

The panel shows recent training return, recent training success, and episode
counts. Per-episode training outcomes and returns are saved to the run's
metrics CSV. Post-training evaluation CSVs are saved to the campaign's
results directory. Use the evaluation episodes to judge docking performance
on repeatable starts.

Open **Training metrics** in the right-hand viewer to watch docking distance
and lateral tracking error as episodes finish. The charts show the last 100
training episodes. The summary uses the last 50 and includes outcomes,
segment reach, recovery counts, and mean earned and lost reward per term.
The evaluation summary reports final distance and aligned approaches on its
own deterministic starts. New run and evaluation CSVs include the
per-episode diagnostics and a JSON reward breakdown. Earlier CSVs retain
their original columns.

**Learning curves** plots trailing 50-episode means of training return,
episode length, docking success, and tractor and trailer heading error.
Switch between simulation steps and completed episodes. Lateral tracking
error remains on **Episode history**. A campaign with evaluation enabled
saves signed lateral and heading traces per control step under its
artifacts directory and lists the paths in the campaign manifest.

**Training metrics → Reward curves** shows the active scenario's per-step
lateral and dock-position terms, including before training begins. Load
the scenario before inspecting the curves. The 30° convex-drift preset
is configs/scenarios/open_dock_arc_30_convex_drift_v1.yaml.

For the paper-inspired Gaussian tracking condition, open
configs/scenarios/open_dock_arc_30_paper_gaussian_v1.yaml. **Reward curves**
shows how the Gaussian varies with lateral and heading error. The three
weights are versioned in the task YAML. The **Rewards** panel allows editing
signed progress and terminal coefficients for this preset.

The 30-degree alignment-weighted progress condition uses
configs/scenarios/open_dock_arc_30_alignment_progress_v1.yaml.
The reward curves show the score used to scale positive progress.
Episode diagnostics log the progress reward and misalignment cost separately.

## Standalone metrics

Run the training CLI with the flags below from the worktree root. Relative
paths in the YAML are interpreted from this directory. Command-line options
override the YAML, including an optional weights-only warm start.

    python -m trailer_docking.training.cli train \
      --config configs/training/ppo_alignment_progress_v1.yaml --metrics-window

The training worker writes each completed episode to its metrics CSV as it
runs. The metrics window reads that CSV in a separate process. Closing the
window leaves training running. To reopen a finished run or attach to its
metrics CSV while training, use:

    python -m trailer_docking.ui.training_dashboard results/RUN_ID

To follow a campaign's latest run, pass its results directory and
the --campaign flag instead. The window has no simulator viewport.

### Models & Evaluate

The model table scans `artifacts/*/checkpoints/*.zip`, including checkpoints
created during earlier application sessions. Select a checkpoint or open one
elsewhere. A portable model contains its training scenario and adopts that
scenario when loaded. Evaluation explicitly selects one of:

- selected PPO checkpoint;
- loaded portable PPO model;
- NMPC;
- LQR; or
- no-steering baseline.

Each can execute in 2D or 3D. Execution is an integration check; successful
learning, controller equivalence, and 2D-to-3D transfer require registered
experiments.

### Advanced scenario

This page edits dock/vehicle overrides, limits, start distributions, planner
sets, domain randomization, MuJoCo-only physics values, and obstacles. Apply
validates and rebuilds the scenario without modifying the frozen base YAML.
Save a scenario under a new versioned name before using it for a significant
run.

## Verification

```bash
# Headless view/controller logic.
.venv/bin/pytest tests/unit/ui/test_ui_controller.py \
  tests/unit/ui/test_ui_framework.py -q

# Real Tk window; requires a desktop session.
.venv/bin/pytest tests/unit/ui/test_ui_window.py -q

# Opens and closes the application automatically.
.venv/bin/python -m trailer_docking.ui.app --smoke-test 2
```

Long PPO curricula and controlled multi-seed reward studies remain CLI
workflows. The UI currently runs a single campaign and does not provide exact
optimizer-state resume, parallel environments, TensorBoard, or curriculum
visualization.
