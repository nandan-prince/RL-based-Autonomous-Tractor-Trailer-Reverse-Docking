# MuJoCo model and simulator contributor guide

This directory is the handoff contract for the 3D implementation. A contributor
should be able to build the first model from this guide without inventing
vehicle dimensions, signs, names, or controller semantics.

## Current state

The first MuJoCo implementation exists and passes the model-level validation
gates below:

- `builder.py` generates the vehicle and dock MJCF directly from the two YAML
  specifications, for every trailer variant, so no dimension is hand-copied.
- The tractor cab, tapered hood, coupling deck, and wheel arches use
  massless, non-contact geometry, as do the visible axles, hubs, and
  trailer suspension mounts. The hidden chassis box defines tractor mass
  and collision.
- `models/compact_semitrailer_v1.xml` and `scenes/nominal_dock_v1.xml` are the
  committed generator output; a test and a CI step fail if they drift.
- `adapter.py` provides `MujocoSimulator`, which accepts `VehicleCommand` at
  `10 Hz` and returns `VehicleState` measured from the semantic sites.
- `ackermann.py` holds the virtual-to-physical steering mapping and its inverse.

The backend conforms to the common simulator protocol in
`simulators/base.py`, and `tests/integration/test_kinematic_mujoco_parity.py`
compares it directly with the project's 2D simulator on shared command
sequences. The Gymnasium task can run on it (`TrailerDockingEnv(backend="3d")`).
PPO can train on this backend, and saved PPO, LQR, and NMPC controllers can all
execute through it from the shared UI/evaluator. These are integration
capabilities, not transfer results. Still open: agreement of episode events
(collision, jackknife, success) with the 2D backend under shared scenarios and
controlled controller-performance evidence. Do not describe transfer as
complete until those exist.

The requirement-by-requirement evidence is summarized in the repository's
[MuJoCo alignment audit](../../../../docs/design/mujoco-alignment-audit.md).

### Using the backend

```python
from trailer_docking.core import (
    VehicleCommand,
    load_dock_configuration,
    load_vehicle_configuration,
)
from trailer_docking.simulators.mujoco.adapter import MujocoSimulator

vehicle = load_vehicle_configuration("configs/vehicles/compact_semitrailer_v1.yaml")
dock = load_dock_configuration("configs/environments/nominal_dock_v1.yaml")
simulator = MujocoSimulator(vehicle, dock)  # dock=None gives a flat yard
state = simulator.reset()  # or reset(tractor_pose, trailer_yaw)
state = simulator.step(VehicleCommand(steering_rate=0.1, target_speed=-0.2))
```

To exercise the current task/controller integration from the repository root:

```bash
# Desktop workflow: select Models & Evaluate, then choose 3D.
.venv/bin/python -m trailer_docking.ui.app \
  --scenario configs/scenarios/curved_docking_mixed_v2.yaml

# Headless classical-controller smoke checks.
.venv/bin/python -m trailer_docking.training.cli compare \
  --controllers lqr,nmpc --backends 3d --episodes 1 --seed 100000
```

For training, leave live 3D rendering off unless visual debugging is required.
First establish the policy in 2D; a short 3D run only proves integration, not
that a policy has learned or transferred.

`reset` takes the same arguments as `VehicleGeometry.assembled_state`. `step`
advances exactly one controller period. `applied_command`, `steering_target`,
`speed_target`, and `wall_contacts()` expose what the plant actually did.

Regenerate the committed MJCF after any specification or tuning change with:

```bash
python -m trailer_docking.simulators.mujoco.builder --write
```

To look at the model and drive it from the keyboard, install the `viz` extra.
On Linux/Windows, run
`python -m trailer_docking.visualization.viewer --mode both`. On macOS, run
the 3D view through `mjpython` and the 2D view through ordinary Python in
separate terminals; the two native GUI event loops cannot share one process.
The exact commands are in the repository README.

### Implementation choices to know about

These are recorded with their evidence in `research/decisions.md` (D-007):

- **Collision masks.** Wheels collide only with the ground and chassis boxes
  only with dock walls. The wheels sit inside the chassis footprint, so without
  masks the front wheels collide with their own tractor.
- **Planar wall collision.** Wall collision volumes span every chassis box
  whatever the configured wall height, so docking collision stays a planar
  footprint test as in 2D; the configured height only sets the visible wall.
- **Thin wheel contact.** Each wheel collides through a `0.02 m` wide cylinder
  on its centre plane; the full-width cylinder carries mass and visuals. A
  full-width rigid cylinder scrubs at both rims and saturated the `200 N m`
  steering actuators.
- **Steering stops.** Each steering joint is limited to exactly the Ackermann
  angles of the `0.50 rad` virtual limit. The measured virtual angle can still
  exceed the limit by about `0.001 rad` through joint-limit compliance.
- **Rear differential.** Rear wheels get individual speed targets consistent
  with the virtual steering angle, so the rear-axle midpoint tracks the
  commanded speed in a turn.
- **Plant limits.** Steering rate, steering angle, speed, and acceleration are
  limited inside `step`; the acceleration ramp is taken from the last applied
  speed target, not from measured speed.
- **MuJoCo-only tuning** (gains, damping, armature, contact solver) lives in
  version-controlled `MujocoTuning` because the version-1 YAML schema has no
  place for it. Its resolved values must be captured in experiment manifests
  until a later schema moves them into configuration.

## Read these sources in order

1. Repository [`AGENTS.md`](../../../../AGENTS.md) for development, evidence,
   and report-update rules.
2. The frozen
   [`vehicle-and-environment-specification.md`](../../../../docs/design/vehicle-and-environment-specification.md)
   for frames, equations, geometry, limits, hierarchy, and change control.
3. [`compact_semitrailer_v1.yaml`](../../../../configs/vehicles/compact_semitrailer_v1.yaml)
   for the machine-readable vehicle authority.
4. [`nominal_dock_v1.yaml`](../../../../configs/environments/nominal_dock_v1.yaml)
   for the machine-readable dock authority.
5. The repository [`architecture.md`](../../../../docs/design/architecture.md)
   for simulator boundaries and dependency direction.
6. `trailer_docking.core.state`, `core.geometry`, and `core.config` for the
   Python contracts the adapter must consume and produce.

The submitted proposal explains motivation and scope, but it does not override
the frozen specification. The YAML files are normative for exact values; the
design document is their required human-readable explanation. Resolve any
disagreement before modeling.

## Installation

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,mujoco]'
.venv/bin/python -m trailer_docking.validation.vehicle_spec
```

The `mujoco` extra installs the official Python distribution. The package
contains the MuJoCo library, so a separate engine download is not normally
required. Use the official
[modeling guide](https://mujoco.readthedocs.io/en/stable/modeling.html) and
[MJCF reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)
for engine behavior rather than copying unofficial XML patterns.

## Fixed cross-simulator conventions

- SI units: metres, seconds, radians, kilograms.
- Body axes: `+x` forward, `+y` left, `+z` up.
- World yaw: zero along `+x`, positive counterclockwise about `+z`.
- Positive steering turns left; positive speed moves forward.
- Articulation is `wrap(tractor_yaw - trailer_yaw)`.
- Shared steering is one virtual bicycle angle, not either wheel angle.
- Shared commands are `(steering_rate, target_speed)` at `10 Hz`.
- The primary PPO/NMPC experiment fixes target speed at `-0.20 m/s`; PPO
  selects only bounded steering rate.
- MuJoCo integrates at `0.002 s`, giving 50 physics steps per control period.
- Planar pose and metrics use semantic sites, never arbitrary body origins.

The adapter must map the virtual steering target to Ackermann left/right wheel
angles using the equation in the frozen specification. Rear-wheel velocity
targets use `omega = target_speed / wheel_radius`. Front-wheel and trailer-wheel
spin joints are passive in version 1.

## Frozen nominal dimensions

| Quantity | Value |
|---|---:|
| Tractor wheelbase | `1.90 m` |
| Tractor body length / width | `2.90 m / 1.00 m` |
| Front and rear track | `0.80 m` |
| Hitch offset from tractor rear axle | `0.00 m` longitudinal, `0.00 m` lateral |
| Hitch height | `0.75 m` |
| Trailer hitch-to-axle distance | `4.00 m` |
| Trailer body length / width | `5.50 m / 1.00 m` |
| Wheel radius / width | `0.30 m / 0.12 m` |
| Steering / steering-rate limits | `0.50 rad / 0.30 rad/s` |
| Hard articulation / mechanical hinge limits | `45 deg / 85 deg` |

Short (`2.00 m`) and long (`5.00 m`) hitch-to-axle variants are generated
from the same parameterized model as the nominal one, as is any custom
geometry set through a scenario. Geometry must stay parameterized rather than
copied into unrelated models.

## Required MJCF API

The exact names below are frozen in `mujoco.required_names`. The Python loader
validates that the configuration retains them, and the implemented adapter
validates that the compiled `MjModel` contains them.

### Bodies

```text
tractor_body
trailer_body
front_left_steer_link
front_right_steer_link
front_left_wheel
front_right_wheel
rear_left_wheel
rear_right_wheel
trailer_left_wheel
trailer_right_wheel
```

### Joints

```text
tractor_free
hitch_yaw
front_left_steer
front_right_steer
front_left_wheel_spin
front_right_wheel_spin
rear_left_wheel_spin
rear_right_wheel_spin
trailer_left_wheel_spin
trailer_right_wheel_spin
```

`tractor_free` should be an MJCF `freejoint`. The hitch and steering axes are
local `+z`; wheel-spin axes are local `+y`. Confirm signs in simulation instead
of assuming XML nesting makes them correct.

### Semantic sites

```text
tractor_rear_axle
tractor_front_axle
hitch
trailer_axle
trailer_rear_face
docking_point
```

In the straight neutral pose with `tractor_rear_axle` at world `(0, 0)`:

| Site | Required world position |
|---|---:|
| `tractor_rear_axle` | `(0.00, 0.00, 0.30)` |
| `tractor_front_axle` | `(1.90, 0.00, 0.30)` |
| `hitch` | `(0.00, 0.00, 0.75)` |
| `trailer_axle` | `(-4.00, 0.00, 0.30)` |
| `trailer_rear_face` | `(-5.00, 0.00, 1.65)` |
| `docking_point` | `(-5.00, 0.00, 0.00)` |

### Actuators

```text
front_left_steer_position
front_right_steer_position
rear_left_wheel_velocity
rear_right_wheel_velocity
```

Actuator gains, damping, armature, inertias, and contact parameters may be tuned
while preserving this API and the configured physical limits. Record every
tuning change and the evidence that motivated it.

## Logical hierarchy

```text
tractor_body [tractor_free]
├── front_left_steer_link [front_left_steer]
│   └── front_left_wheel [front_left_wheel_spin]
├── front_right_steer_link [front_right_steer]
│   └── front_right_wheel [front_right_wheel_spin]
├── rear_left_wheel [rear_left_wheel_spin]
├── rear_right_wheel [rear_right_wheel_spin]
└── trailer_body [hitch_yaw]
    ├── trailer_left_wheel [trailer_left_wheel_spin]
    └── trailer_right_wheel [trailer_right_wheel_spin]
```

XML may be factored with `<include>`, but the compiled hierarchy and names must
remain equivalent. Put reusable vehicle MJCF in `models/`, complete dock/yard
worlds in `scenes/`, and optional appearance assets in `assets/`.

## Geometry and contact standards

- Use primitive boxes/cylinders for collision and separate visual geoms from
  collision geoms. Decorative meshes must never define experimental collision
  behavior.
- The planar projection of collision boxes must exactly match the configured
  tractor and trailer footprints.
- The hitch is a passive yaw joint with a mechanical range of `+-85 deg`.
  Episode safety still terminates at `+-45 deg`.
- Version 1 has no suspension. It has one tractor rear axle and one trailer
  axle represented by left/right wheels.
- The nominal initial physical values are `760 kg` tractor chassis,
  `1180 kg` trailer body, `10 kg` per wheel, gravity `[0, 0, -9.81]`, and
  friction `[1.0, 0.005, 0.0001]`. Treat these as baselines to validate, not
  literature-proven ground truth.
- If MJCF must repeat YAML numbers, keep YAML authoritative and add a parity
  test that detects drift. Prefer a small deterministic generator or model
  builder once multiple vehicle variants are required.

## Implemented files

The current implementation has this layout:

```text
mujoco/
├── adapter.py                         # Shared command/state translation
├── ackermann.py                       # Virtual/physical steering mapping
├── builder.py                         # Configuration-driven MJCF generation
├── models/
│   └── compact_semitrailer_v1.xml     # Reusable vehicle model
├── scenes/
│   └── nominal_dock_v1.xml            # Complete nominal docking scene
└── assets/                             # Optional visual-only assets
```

Put MuJoCo integration tests under `tests/integration/mujoco/`. Reusable Python
logic belongs in the package, not in one-off scripts or notebooks.

## Implemented development sequence

Steps 1--7 below are complete and covered by tests:

1. Compile the primitive vehicle skeleton with every required name.
2. Match all six neutral semantic-site positions and collision footprints.
3. Verify a free tractor and passive hitch settle without explosive contacts.
4. Add passive wheel spin and Ackermann steering position actuators.
5. Add rear-wheel velocity actuation and verify forward/reverse signs.
6. Generate the nominal dock from environment YAML and verify wall contacts.
7. Translate `VehicleCommand` to actuators and named MuJoCo state to
   `VehicleState`.

The remaining step is direct parity against the project 2D simulator, followed
by controller integration. Current trajectory checks use a test-local RK4
integration of the frozen equations.

## Required validation gates

- The MJCF compiles with the supported MuJoCo dependency and every required
  body, joint, site, and actuator resolves by name.
- Neutral-site positions and body dimensions match configuration within a
  documented numerical tolerance.
- Positive yaw, steering, steering rate, and articulation match shared signs.
- From yaw zero, positive speed moves toward world `+x` and negative speed
  moves toward world `-x`.
- Equal left/right steering targets produce straight wheels; virtual steering
  reconstructs from the physical angles consistently.
- The `10 Hz` command boundary is independent of the `0.002 s` physics step.
- Dock collision, hard jackknife termination, and docking error use the same
  geometry and thresholds as 2D.
- A fixed command sequence is repeatable and qualitatively agrees with the 2D
  backend. Exact trajectories are not expected because MuJoCo adds contacts
  and actuator dynamics.
- `ruff`, `mypy`, unit tests, MuJoCo integration tests, and the vehicle-spec
  conformance command pass before handoff.

## Contribution and evidence rules

Do not silently change a frozen sign, dimension, name, command, controller
period, success rule, or safety threshold. Such a change requires coordinated
updates to both YAML specifications, the frozen design document, 2D and MuJoCo
tests, the decision log, and the living paper. Keep screenshots and videos as
debugging evidence, but preserve machine-readable manifests and metrics for any
claim used in the report.

The model-level MuJoCo handoff is complete: another contributor can install the
extra, load the named scene, run the tests, reproduce the neutral pose, and
trace model values to versioned sources. The research handoff is not complete
until 2D event parity and controller transfer are evaluated.

## Interactive PPO replay

On macOS, run the native viewer from the checkout root:

```bash
PYTHONPATH=src .venv/bin/python .venv/bin/mjpython \
  -m trailer_docking.visualization.policy_viewer \
  --bundle PATH/policy.dockpolicy.zip --seed 200002 --speed 3
```

Use the Python and `mjpython` from the checkout's environment. On Linux or
Windows, invoke the module with the environment's Python directly. The
viewer starts paused. Press Enter to play or pause and R to reset the same
episode. The mouse controls the native camera. The window remains open at
episode termination for inspection.
