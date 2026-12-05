# Maneuver demonstration recordings (90-degree start, blocked route)

Six recordings of one hand-built episode: the full-size tractor-semitrailer
starts at 90 degrees to the dock axis with a container on the direct line to
the door, so the planned route pulls forward and then backs around it.
Playback is 4x. These are demonstrations, not evaluation results.

| File | Simulator | Outcome |
|---|---|---|
| `PPO_2D-kinematic_90deg-start_blocked-route.mp4` | 2D kinematic | Docked, 836 steps, 6 cm lateral |
| `PPO_3D-MuJoCo_90deg-start_blocked-route.mp4` | MuJoCo | Docked, 960 steps, 6 cm lateral |
| `NMPC_2D-kinematic_90deg-start_blocked-route.mp4` | 2D kinematic | Docked, 1285 steps, <1 cm lateral |
| `NMPC_3D-MuJoCo_90deg-start_blocked-route.mp4` | MuJoCo | Docked, 1463 steps, <1 cm lateral (after the speed-state fix below) |
| `LQR_2D-kinematic_90deg-start_blocked-route.mp4` | 2D kinematic | Failed: jackknife at 476 steps |
| `LQR_3D-MuJoCo_90deg-start_blocked-route.mp4` | MuJoCo | Failed: 1500 steps without docking |

## How to read them

- **The layout was picked, not sampled.** About ten 90-degree layouts were
  built by hand and this is the one where PPO docks in both simulators. PPO
  docked in 2D on 6 of the 8 layouts the planner could solve, and in MuJoCo
  on 1 of the 6 tried there.
- **90 degrees is outside the PPO training distribution**, whose starts lie
  within 0.3 rad of the dock axis.
- **NMPC first stopped on the time limit in MuJoCo on all 6 layouts tried.**
  It planned from the measured speed, which the MuJoCo drive follows too
  slowly; it now plans from its last commanded speed (decision D-029
  addendum 2) and the NMPC MuJoCo video was re-recorded with that fix. The
  other five videos predate it; the 2D NMPC outcome is unchanged.
- **The maneuver task has not been validated in MuJoCo.** All methods were
  developed and tuned in the 2D simulator.
- **The planner finds no route for some blocked layouts** and falls back to a
  line that no method can follow.

## Reproducing

The PPO policy is the variant-Q seed-0 bundle of experiment
`20261204-1235_ppo_yardman8-q-s0` (kept locally under the ignored
`artifacts/` folder, not in the repository). From the repository root:

```bash
MPLBACKEND=Agg python reports/maneuver_demo/record_methods.py \
  <policy_bundle.dockpolicy.zip> \
  reports/maneuver_demo/scenario_90deg-start_blocked.yaml 1 <output_dir> \
  ppo,nmpc,lqr 2d,3d 90deg-start_blocked-route "90 deg start, blocked route"
```

Rendering is off-screen; no window is opened.
