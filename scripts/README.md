# Scripts

Training and evaluation use the package entry points listed below. This
directory holds command-line entry points such as:

- training PPO
- evaluating one or more controllers
- rendering a deterministic rollout
- validating 2D/MuJoCo interface parity

Reusable implementation belongs under `src/trailer_docking`, not in scripts.
Scripts should resolve versioned configurations, print or save their
fingerprints, accept an explicit seed, and write evidence under a unique
experiment ID. They must not contain a second implementation of dynamics,
observations, rewards, controllers, or metrics.

Currently implemented utility entry points live in the package and can be run
directly:

```bash
.venv/bin/python -m trailer_docking.validation.vehicle_spec
.venv/bin/python -m trailer_docking.simulators.mujoco.builder
.venv/bin/python -m trailer_docking.visualization.viewer --mode 2d
.venv/bin/python -m trailer_docking.evaluation.runner --controller lqr
.venv/bin/python -m trailer_docking.evaluation.runner --controller nmpc
.venv/bin/python -m trailer_docking.environments.viewer
.venv/bin/python -m trailer_docking.ui.app
.venv/bin/python -m trailer_docking.training.cli --help
.venv/bin/python -m trailer_docking.training.cli test --lqr --episodes 20
```

The UI and training CLI need the `train` extra. `training.cli` trains PPO campaigns, runs
docking tests, and exports policy bundles; it writes each run under a unique
experiment ID.

The evaluation runner also supports explicit MP4 generation with `--record`.
Recording is kept outside controller implementations and writes regenerable
media under the ignored `artifacts/` tree by convention.

See the root README for platform-specific MuJoCo 3D viewer commands.

For the 40-door campus and the original preplanned demonstration, see
the [LTL service-center guide](../docs/design/ltl-service-center.md).

## Live MuJoCo controller comparison

On macOS, launch the full-size rig in placement mode from the repository root.

```bash
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --place
```

Add `--obstacles` to load the saved two-obstacle detour layout. Launch without
flags for the fixed 90° route. On other platforms, run the script directly with
the virtual environment's Python.

| Key | What it does |
| --- | --- |
| `E` | Start editing the rig pose. |
| `Up` / `Page Down` | Move the trailer tail 1 m away from or toward the dock. |
| `Left` / `Right` | Move the trailer tail laterally by 1 m. |
| `Down` | Hide or show all plots. |
| `6` / `7` | Decrease or increase trailer yaw by 15°. |
| `8` / `9` | Decrease or increase the hitch angle by 5°. |
| `P` | Ask Hybrid A* for a route from the edited pose to the dock. |
| `Enter` | Run or pause the controller. |
| `Esc` | Close the viewer and its control panels. |
| `1` / `2` / `3` / `4` | Select fixed-speed PPO, learned-speed PPO, maneuver NMPC, or B4 PPO. |
| `R` | Reset to the current route's starting pose. |
| `M` | Return to a fixed 90° route and switch its side. |
| `N` | Bring the separate Sensor Noise panel forward or reopen it. |
| `.` / `F8` | Show the door and trailer-start controls in the 40-door campus. |
| `[` / `]` | Lower or raise position noise by 0.05 m. |
| `-` / `=` | Lower or raise angular noise by 0.25°. |

The route setup panel follows the rig's site coordinates as you place it.
Choose a free door and click **Select door and plan from live pose** to use
the current rig position. Use **Plan with entered pose** to supply coordinates
manually. Planning and editing preserve the camera. Press F9 to change the
camera preset explicitly.

Switching controllers resets the run and reuses the planned route and starting
pose. The viewer reports invalid poses or planner failure. Policy 1 uses fixed
reverse speed, so it cannot execute a route's forward segments.

For newly placed starts, the viewer first searches with a shorter straight
connector to the planned route. If that search fails, it retries with the
standard connector limit.

The **MuJoCo Sensor Noise** window opens beside the viewer. Edit either field
and click **Apply to next run**. The panel confirms whether the values are
active or queued, and the viewer shows the active noise. The next fresh
episode starts with the queued values. Press `R` to reset to the same start
and route, or press `Enter` once the current episode finishes to replay it.
A pause and resume preserves the current episode's noise. Use
`--no-noise-panel` to start with the keyboard controls alone.

To initialize the controls at specific values, use the following command.

```bash
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --place \
  --noise-position-m 0.40 --noise-angle-deg 0.50 --seed 820000
```

The inputs are Gaussian standard deviations. Position applies to independent
measurements on each axis. The angular standard deviation applies to separate
draws for tractor heading and hitch angle. An omitted input defaults to zero.
Two zeros give exact state. Custom startup values cannot be combined with
`--noise-level`. The viewer displays the active values throughout the run.

The startup presets range from `--noise-level 0` through `--noise-level 5`.
Each run restarts the observer and seeded noise stream.
Measured pose is noisy while planning, physics, and scoring use the true state.

The charts occupy a compact 2×2 grid in the upper-right and keep recording
while hidden. The speed chart shows
the target and simulated speed for the last 12 simulated seconds. Negative
speed means reverse. The three tracking charts show signed tractor and trailer
heading errors and the trailer-tail lateral offset relative to the route. Their
shared distance axis starts at zero and accumulates the true trailer-tail motion
in both directions. Under sensor noise, the charts overlay the controller's
filtered estimates on the true errors. The histories clear between runs. Long
tracking histories are sampled for display to fit MuJoCo's figure buffer.
Use `--no-tracking-plots` to bypass tracking-chart telemetry and show only speed.

## Compact PPO signed-speed policy

Train one variable-reverse policy on straight and mirrored 30° routes.
From the repository root, use the environment configured below and check
the scenario before launching training.

```bash
.venv/bin/python -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml --check

experiment_id="$(date +%Y%m%d-%H%M)_ppo_compact-variable-reverse"
.venv/bin/python -u -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_variable_reverse_mixed_v1.yaml \
  --experiment-id "$experiment_id"
```

The separate ablation below uses its own configuration.

## Compact PPO speed-control ablation

Use this runbook on the training machine from the repository root. Transfer
the checkout including the new module and YAML files. This study does not
depend on the local `artifacts/controller-worktree` snapshot or any previous
checkpoint.

### Set up and run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,viz]'
.venv/bin/python -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_speed_ablation_v1.yaml --check

experiment_id="$(date +%Y%m%d-%H%M)_ppo_compact-speed-ablation-v1"
.venv/bin/python -u -m trailer_docking.training.speed_ablation \
  --config configs/training/ppo_compact_speed_ablation_v1.yaml \
  --experiment-id "$experiment_id"
```

`--check` is a non-training preflight. The second command that invokes the
module launches the study. To run it on a remote machine, keep the process
in an existing persistent shell session. The config is
`configs/training/ppo_compact_speed_ablation_v1.yaml`. By default the study
trains **12 policies**, two routes × two arms × three seeds, for 2 million
steps each on CPU. PPO collects full rollouts, so realized steps are rounded
up to the next rollout boundary. The final checkpoint from each run is
evaluated once on the same 100 frozen starts for its route.

The fixed-speed arm outputs steering rate at −0.20 m/s. The signed-speed
arm outputs steering rate and a bounded target speed from −0.20 to
+0.20 m/s. Both use the compact rig, same path preview and observation
vector, and the historical 30° Gaussian alignment/proximity shaping.
There is no gear-preview feature, time penalty, or 90° full-rig shaping in
this study. Straight and mirrored 30° approaches are **trained separately**.
Both arms start from random weights. The standard checkpoint loader cannot
directly load a one-action policy into a two-action network. A deliberate
partial-transfer implementation is possible but is outside this experiment.

### Watch and collect the figures

While training, open `reports/presentation/<experiment-id>/live.html` in a
browser on the training host. It refreshes automatically, including when
the next policy starts. The live figure updates on completed episodes,
generally every 15 seconds at most; before the first completed episode,
use the terminal's step counter. On a headless remote host, copy
`live.png` periodically or serve just the experiment folder on loopback
and forward that port over SSH:

```bash
# On the training host, in a separate shell
.venv/bin/python -m http.server 8765 --bind 127.0.0.1 \
  --directory "reports/presentation/<experiment-id>"

# On your local machine, in a separate shell
ssh -N -L 8765:127.0.0.1:8765 user@training-host
# Then open http://127.0.0.1:8765/live.html locally.
```

Each completed seed gets PNG/SVG learning curves. At completion, the
presentation folder also gets `straight_learning_curves.*`,
`arc30_learning_curves.*`, `heldout_success.*`, `heldout_by_seed.csv`,
and `heldout_summary.json`. The curves include return, docking success,
cross-track and trailer-heading error, peak articulation, and forward
distance. Each trace is a trailing 50-episode training average (or fewer
until episode 50); held-out success is plotted separately.

Bring back the presentation subfolder, `results/<experiment-id>/`, and
`configs/experiments/<experiment-id>.yaml` together. Checkpoints are under
`artifacts/<experiment-id>/` and can be transferred separately if needed.
For the slide, report held-out docks per seed and the paired wins/losses,
along with jackknifes, timeouts, and forward motion where relevant. Compare
maneuver time among successes with that condition stated. Both arms have the
same max reverse speed, so the intervention tests the value of slowing,
stopping, or pulling forward, including any exploration cost.

Avoid changing the reward, training budget, or test set after seeing the
held-out results. If interrupted, the runner records an incomplete manifest
and preserves available checkpoints and CSVs. Relaunch with a **new ID**;
the runner refuses to overwrite an existing experiment and does not resume it.

`evaluate_ladder.py` reruns the feature-ladder systems (PPO rungs B0 to B4,
NMPC and LQR) on the open, obstacle and hard test conditions with the weights
in `models/`. Pass `--all` or individual specs, and a new `--output` directory.
