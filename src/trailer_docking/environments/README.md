# Gymnasium docking environment

## Set up the 40-door campus for PPO

Run these commands from the repository root. If `.venv` already exists, reuse it.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train,viz]'
```

Open the 2D campus and run a straight reverse into Door 30.

```bash
.venv/bin/python -m trailer_docking.environments.viewer --scenario campus --door 30 --demo
```

The desktop viewer starts fullscreen. Press **F11** to toggle fullscreen,
**Esc** to close, or launch with `--windowed`. Omit `--demo` for keyboard
control. To set a different start, pass
`--start-tail X Y YAW_DEG HITCH_DEG`. These are the trailer tail's site
coordinates in metres, its site heading, and tractor yaw minus trailer yaw
in degrees, in that order. Pick any free door on either face.

For headless training, use the registered Gymnasium entry point.

```python
import gymnasium as gym
import trailer_docking.environments

with gym.make("CampusDocking-v0", door=30) as env:
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`CampusDocking-v0` uses the full-size rig in the same 320 m × 200 m map
as MuJoCo, including the 40 door locations, the perimeter, buildings, parked
and staged trailers, and the physical walls of the assigned bay. It needs no
MuJoCo installation. Its default action is a normalized steering rate and
signed speed, in that order, and its default observation has 23 components
including route preview and gear-change features. The standard reward and
episode settings are in
[`service_center_campus_maneuver_v1.yaml`](../../../configs/environments/service_center_campus_maneuver_v1.yaml).
Pass `task_path` to select a separately configured reward or observation.

By default the environment resets to the same aligned start and reuses the
route. Supply `start_tail=(x, y, yaw_deg, hitch_deg)` at construction or in
`env.reset(options={"start_tail": (...)})` to plan a different start. The
door is fixed per environment instance. A multi-door PPO experiment can
instantiate multiple environments and explicitly choose its start/door
distribution. The 2D task controls one rig. See the
[MuJoCo fleet instructions](../../../docs/design/ltl-service-center.md#multi-rig-mujoco-campus)
to run several rigs together.

## Existing compact and 20-door environments

`TrailerDockingEnv(backend="3d")` runs the same task on the MuJoCo plant:
observation, reward, and events are computed from the shared planar state in
both cases, but agreement of episode events between the two plants has not
been validated. Everything below describes the default 2D backend.

The current compact task is `gymnasium-docking-v2`. It adds dense reduction
rewards for trailer-tail path distance and trailer-heading error while
retaining the original absolute tracking and safety terms. Version 1 remains
available so earlier runs retain their exact reward definition.

`TrailerDockingEnv` composes the verified kinematic plant, reference path,
path-relative observation, dock collision geometry, jackknife detection,
docking success, reward, timeout, and rendering. It is registered as
`TrailerDocking-v0` when `trailer_docking.environments` is imported.

## Interactive keyboard control

```bash
.venv/bin/python -m trailer_docking.environments.viewer
```

The viewer defaults to the full-size service-center scenario: a 5.8 m tractor,
14.0 m semitrailer, a 200 m by 100 m paved yard, and 20 building doors along
the bottom x-axis. The active 18 m loading zone is indicated by its floor
color; it has no physical or collidable side walls. The building/rear boundary
remains collision geometry. Manual limits are 2 m/s forward and 1 m/s reverse.
The service-center terminal jackknife threshold is 60 degrees, with the soft
warning retained at 35 degrees.
Use `--scenario compact` to display the compact research baseline instead.

Use Up/Down for forward/reverse, Left/Right to change the desired steering
angle, Space to stop, and R or Backspace to reset. Add `--demo` for the tested
straight reverse that reaches docking success, `--random-start` for a seeded
offset, or `--variant short|nominal|long` to change trailer length.

The registered `TrailerDocking-v0` still defaults to the compact baseline so
adding the visual service-center scenario does not silently change controller
experiments. Pass the three service-center configuration paths explicitly when
an algorithm experiment is intended to use the full-size scenario.

An explicit reference can be supplied independently of the reset state with
`TrailerDockingEnv(reference_path=path)` or
`reset(options={"reference_path": path})`. This is the required mode for paired
LQR, NMPC, and PPO evaluation: randomizing the vehicle must not move the path
to meet the randomized start.

## Gymnasium API

```python
import gymnasium as gym
import trailer_docking.environments  # registers TrailerDocking-v0

env = gym.make("TrailerDocking-v0")
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

The default `fixed_reverse` mode has one normalized steering-rate action and
uses the frozen `-0.2 m/s` target. This is the PPO/NMPC comparison contract.
The viewer uses `action_mode="teleop"`, whose second normalized action controls
speed for manual debugging. Both modes use the same plant and event logic.
The shared controller conventions and PPO handoff are specified in
[`controller-interface.md`](../../../docs/design/controller-interface.md).

The 21-element float32 observation is bounded to `[-1, 1]` and contains path
lateral error, sine/cosine heading errors, articulation and rate, steering
state, speed, remaining distance, goal-pose error, and three local preview
points. The current version-2 task also rewards reductions in trailer-tail
distance and trailer-heading error, with a configurable multiplier when tail
distance worsens. Absolute tracking penalties remain active. `info` reports
every reward component, applied command, collision
contacts, articulation state, trailer containment, docking errors, progress,
success, and termination reason.

### Maneuver variant

`action_mode="maneuver"` is a separately named task variant, not the
comparison contract. It has two normalized actions, steering rate and target
speed (forward or reverse, scaled by the matching speed limit; the plant's
acceleration limit still applies). Its observation appends the route's driving
direction and the distance to the next gear change, then, when the task file
sets `observation.clearance_rays`, two fans of ground-truth range readings
(tractor first, then trailer). The length is
`15 + 2 * previews + 2 + 2 * clearance_rays`. Optional reward terms
`articulation_soft`, `clearance`, `wrong_direction`, and `speed_change` are
active only when a task file gives them a positive weight. `reward.lateral_error_saturation` bounds the lateral penalty. Two optional
observation keys, `observation.lateral_scale` and `observation.distance_scale`
(metres that map to 1), replace the default normalization by bay width and
route length, which on a 50-100 m yard route shrinks docking-size errors and
the preview points to a few hundredths. `episode.stall_steps` ends an episode
as a time limit (with `info["stalled"]`) after that many control steps
without 0.05 m of new progress along the route; `reward.stall` charges a
penalty once when that happens (in the one study that used it, no seed
learned). All default to off. `info` adds
`route_direction`, `route_has_directions`, and `obstacle_clearance`. Obstacles
can be replaced per episode with `reset(options={"obstacles": (...)})`.
The `hybrid_astar` planner produces forward/reverse routes for this variant
(see `research/decisions.md`, D-023 and D-024). On a maneuver scenario the LQR
and NMPC factories return two-action controllers that follow the same route
with the same vehicle constants (D-029).

Episodes terminate on docking success, collision, jackknife, or leaving the
workspace. Reaching the step limit is a Gymnasium truncation. Event logic is
independent of reward. Settings are versioned in
[`gymnasium_docking_v2.yaml`](../../../../configs/environments/gymnasium_docking_v2.yaml).

## Verification

```bash
.venv/bin/pytest tests/unit/paths tests/unit/safety -q
.venv/bin/pytest tests/unit/environments tests/unit/observations -q
.venv/bin/pytest tests/integration/gymnasium -q
.venv/bin/pytest tests/integration/test_backends_and_randomization.py -q
```

The suite runs Gymnasium's checker, seeded reset comparisons, fixed and
teleoperation actions, every terminal outcome, invalid actions, every trailer
variant, 1,000 random steps, RGB rendering, and a complete straight reverse to
collision-free docking success.

For a quick teammate check of the current curved task:

```bash
.venv/bin/python -m trailer_docking.ui.app \
  --scenario configs/scenarios/curved_docking_mixed_v2.yaml
```

Use learning rate `0.0003`. Start with the 2D backend when diagnosing policy
learning; live MuJoCo rendering substantially reduces training throughput.
