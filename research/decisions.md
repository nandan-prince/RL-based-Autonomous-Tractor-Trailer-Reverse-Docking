# Research and engineering decisions

This log records decisions that affect reproducibility, interpretation, or the
eventual report. It complements the frozen design documents; it does not replace
them.

## D-001 — Versioned compact vehicle baseline

**Date:** 2026-11-11  
**Status:** accepted and implemented at the configuration/geometry layer

The first cross-simulator vehicle is `compact-semitrailer-v1`, based on the
NMPC paper's compact experimental scale. The nominal hitch is on the tractor
rear axle, while a signed hitch offset remains configurable to represent the
trajectory-state paper's more general geometry. Short, nominal, and long
trailer variants change hitch-to-axle distance through configuration rather
than separate code paths.

This is a development and literature-aligned baseline, not a permanent claim
that a compact vehicle is representative of a full-size highway combination.
A highway-scale vehicle can be added under the same schema with a new
specification ID.

## D-002 — Initial control authority

**Date:** 2026-11-11  
**Status:** accepted; enforced by both plants and the primary Gymnasium action

The primary PPO-versus-NMPC comparison uses bounded steering rate as the only
controller-selected action and a fixed reverse-speed target of `-0.2 m/s`.
Steering angle remains vehicle state. The shared command retains `target_speed`
so scripted tests and later experiments can vary it without changing the
interface. Giving either controller velocity authority will be a separately
identified experiment.

The `0.3 rad/s` steering-rate limit is a project engineering choice, not a
reported parameter from either core paper, and should later receive a
sensitivity check.

## D-003 — Configuration as executable source of truth

**Date:** 2026-11-11  
**Status:** implemented

Vehicle and dock dimensions, limits, timing, semantic sites, and MuJoCo names
are loaded from strict versioned YAML. Unknown, missing, non-finite, or
inconsistent values fail explicitly. `schema_version` identifies the software
contract; `specification_id` identifies a parameter set. Normalized SHA-256
fingerprints will connect future experiments to exact inputs.

## D-004 — Primitive state with derived articulation

**Date:** 2026-11-11  
**Status:** implemented

The external state stores tractor pose, trailer pose, hitch position, steering,
speed, yaw rates, and time. Articulation angle and articulation rate are derived
from those primitives and cannot be independently written. Serialized derived
values are checked on load so contradictory state is rejected.

The state may contain redundant geometric measurements because MuJoCo will
observe multiple semantic sites. Geometry residuals quantify disagreement
instead of silently repairing it. The 2D model will construct states that
satisfy the rigid constraint exactly.

## D-005 — Living IEEE-format report

**Date:** 2026-11-11  
**Status:** implemented as a manuscript scaffold

The repository report uses generic IEEE conference formatting through
`IEEEtran`, without claiming a target venue. The report is maintained alongside
development and separates implemented, planned, and open work. The immediate
deliverable remains the course report; adaptation to a particular publication
template requires an explicit later decision.

## D-006 — MuJoCo model API and contributor handoff

**Date:** 2026-11-11  
**Status:** superseded by implemented model decision D-007

The version-1 MuJoCo interface freezes names for the free joint, hitch,
steering links and joints, every wheel body and spin joint, six semantic sites,
and four steering/drive actuators. The complete contract lives in the vehicle
YAML, strict configuration validation, frozen design specification, and the
MuJoCo contributor guide. This avoids coupling the adapter to MJCF
element order or to undocumented names selected independently by the 3D team.

Collision geometry uses primitives that match the planar footprints and
decorative meshes remain visual-only. D-007 records the subsequent vehicle,
dock, and adapter implementation; D-009 records the later direct comparison
with the project 2D simulator.

## D-007 — First MuJoCo vehicle, dock, and adapter

**Date:** 2026-11-11
**Status:** implemented; the later direct 2D comparison is recorded in D-009

The MJCF is generated from the vehicle and dock YAML by
`simulators/mujoco/builder.py`; the committed XML files are generator output
guarded by a drift test. `MujocoSimulator` exposes the shared command and state
contract at the `10 Hz` controller period with 50 physics steps per command.

Modeling choices made while validating the model, with the observation that
motivated each:

- *Collision masks.* Wheels collide only with the ground; chassis boxes only
  with dock walls. The front wheels lie inside the tractor collision box and
  are grandchildren of the tractor body, so MuJoCo's parent-child filter does
  not exclude that contact.
- *Planar wall collision.* Dock wall collision volumes extend above every
  chassis box regardless of the configured wall height, which only sets the
  visible wall. A wall lower than the trailer floor (`0.75 m`) otherwise let
  the trailer reverse `4 m` through the back wall with no contact reported.
- *Thin wheel contact geometry.* With full-width `0.12 m` cylinders the two rim
  contacts scrub whenever a wheel yaws. Steering then needed the full
  `200 N m` actuator limit and reached only about `0.04 rad/s` of the
  commanded `0.30 rad/s`. Collision now uses a `0.02 m` cylinder on the wheel
  centre plane while the full-width cylinder keeps the mass and inertia.
  Steering tracks the ramp within `0.003 rad` and holds within `0.0013 rad`.
- *Steering servo.* `kp = 20000 N m/rad`, joint damping `120 N m s/rad`,
  armature `1.0 kg m^2`, with mechanical stops at the Ackermann angles of the
  virtual limit. Measured overshoot past `0.50 rad` is at most `0.0012 rad`.
- *Drive.* Velocity servos with `kv = 1500 N m s/rad` and a rear differential
  term. With the differential, steady turning speed was `0.1993 m/s` for a
  `0.2 m/s` target, against `0.1984 m/s` without it.
- *Contact solver.* Elliptic friction cones with `impratio = 10` and the
  `implicitfast` integrator, chosen to suppress lateral tire creep.
- *Acceleration limit.* The speed target ramps from the last applied target,
  not from measured speed, so a lagging plant cannot stall the ramp.

Evidence from the automated tests (nominal variant, flat ground): neutral
semantic sites match the configuration to `1e-9 m`; an S-shaped `3 m` maneuver
at `+-0.2 m/s` ends within `0.009 m` and `0.001 rad` of an RK4 integration of
the specification's on-axle equations. These numbers come from the test
scenario only and are not a transfer result.

The MuJoCo-only tuning values live in `MujocoTuning` in code because the
strict version-1 YAML schema has no field for them. Moving them into the
vehicle configuration needs a schema revision.

## D-008 — MuJoCo alignment audit and verification scope

**Date:** 2026-11-12
**Status:** accepted

The first MuJoCo implementation was re-audited against the frozen vehicle and
dock contracts after merge. Geometry, semantic sites, names, signs, Ackermann
mapping, command limits, timing, configured physical values, dock outlines,
collision behavior, variants, deterministic stepping, and low-speed agreement
with the specified equations are covered by automated tests. The detailed
matrix is stored in `docs/design/mujoco-alignment-audit.md`.

At the time of this audit, direct parity with the project 2D simulator,
environment-level safety and success events, and controller transfer remained
unverified. D-009 records the subsequent plant-level parity work; event parity
and controller transfer still require higher layers. MuJoCo-only tuning remains
versioned in `MujocoTuning` rather
than in the YAML fingerprint. Until a configuration-schema revision, every
reported MuJoCo experiment must capture the Git revision and complete resolved
tuning values in its manifest.

Static analysis and branch-aware coverage now include the non-interactive
MuJoCo adapter, Ackermann mapping, and generator. Interactive GUI loops remain
outside the coverage gate and are checked through focused viewer tests and
manual smoke use.

## D-009 — Canonical two-dimensional kinematic backend

**Date:** 2026-11-12
**Status:** implemented and engineering-validated

The canonical 2D plant integrates the independent state
`[tractor_x, tractor_y, tractor_yaw, trailer_yaw, steering_angle, speed]` with
fixed-step classical RK4. At the frozen timing this means five `0.02 s`
substeps per `0.10 s` controller command. The simulator applies the shared
command supervisor once per command period, uses bounded acceleration to reach
the applied speed target, and holds the applied steering rate through the
substeps.

The trailer yaw equation includes both signed longitudinal and lateral tractor
hitch offsets. Hitch and trailer positions are reconstructed from shared rigid
geometry rather than integrated, preventing constraint drift. This keeps the
nominal on-axle case and configured off-axle variants in one implementation.

Automated tests cover analytic derivatives, forward and reverse motion,
constant steering, articulation response, angle wrapping, acceleration and
steering limits, exact rigid reconstruction, timestep convergence,
determinism, variants, and invalid input. Shared forward and reverse command
sequences also compare the 2D plant directly with MuJoCo. This is
plant-model validation, not evidence of controller transfer, docking success,
or physical fidelity.

## D-010 — Versioned Gymnasium docking task and teleoperation mode

**Date:** 2026-11-12
**Status:** implemented and engineering-validated

The primary `TrailerDocking-v0` action remains one normalized steering-rate
command at the configured fixed reverse target. A separately named `teleop`
mode adds normalized speed authority only for manual debugging and scripted
plant demonstrations; it does not change the planned PPO/NMPC comparison.

The task composes the canonical kinematic backend with goal-to-start reference
polylines, decreasing-progress preview sampling, chassis-footprint collision,
soft/hard articulation classification, docking-point success, workspace and
timeout events, a bounded 21-element path-relative observation, and a fully
decomposed reward. Episode events are evaluated independently from reward.
Scenario, preview, timeout, and reward values are fingerprinted from
`configs/environments/gymnasium_docking_v1.yaml`.

Validation includes Gymnasium's checker, deterministic and randomized seeded
resets, both action modes, each terminal/truncation path, invalid-action
atomicity, all trailer variants, a 1,000-step randomized stress rollout, RGB
rendering, and a complete default straight reverse. The latter reaches docking
success after 486 controller steps without collision. This establishes task
functionality, not controller performance or a comparative experiment.

## D-011 — Separate full-size service-center demonstration scenario

**Date:** 2026-11-12
**Status:** implemented for the interactive 2D environment

The compact paper-aligned vehicle remains the default `TrailerDocking-v0`
research baseline. A separately versioned service-center scenario is added for
human-scale inspection and teleoperation: a 5.8 m tractor, 14.0 m by 2.55 m
semitrailer, 18.0 m active loading zone, 20-door building façade, and a
200 m by 100 m maneuvering workspace. The building runs along the bottom
x-axis, with the active door centered at $x=100$ m. The interactive viewer
selects this scenario by default and can return to the compact baseline with
`--scenario compact`.

The active loading zone is a colored floor target rather than a parking slot
bounded by physical side walls. Its two longitudinal edges are absent from
both rendering and collision geometry; bay width still participates in the
complete-trailer containment success check. The service-center façade outside
the active door and rear boundary remain collidable. Manual limits are 2 m/s
forward and 1 m/s reverse so movement is observable across the larger yard. A
straight reverse acceptance rollout reaches docking success after 325 control
steps without collision. These values are demonstration configuration choices,
not identified real-vehicle parameters or controller results. Any future
algorithm experiment using this scenario must identify its three configuration
fingerprints separately from the compact baseline.

The full-size interactive scenario uses a $60^\circ$ terminal jackknife
threshold, while retaining its $35^\circ$ soft warning. This is deliberately
separate from the compact cross-simulator baseline, whose frozen hard threshold
remains $45^\circ$.

The service view is a rigid presentation transform of the dock-local state:
$(x_s,y_s,\psi_s)=(100-y_d,x_d,\psi_d+\pi/2)$. A regression test with unequal,
nonzero tractor and trailer headings requires the transformed body hitch points
and transformed hitch marker to coincide. This guards visualization integrity;
it does not alter the kinematic state or task calculations.

## D-012 — Learning pipeline reconciled onto the 2D Gymnasium task

**Date:** 2026-11-13
**Status:** implemented and software-tested; no registered experiment

The learning-pipeline and control-UI skeleton was first written against
MuJoCo, with its own reference path, tracker, observation, collision, success
rule, reward, and environment, before the canonical 2D backend (D-009) and
Gymnasium task (D-010) existed. The two lines were reconciled as follows.

- *One task definition.* `TrailerDockingEnv` and its path, tracking,
  observation, collision, jackknife, success, and reward modules are kept
  unchanged. The skeleton's duplicate environment, curve-then-straight
  planner, trailer-axle path type, tracker, observation layout, and
  docking-outcome module were removed.
- *Scenario wrapper.* `training/environment.py` wraps `TrailerDockingEnv` in
  `fixed_reverse` mode (D-002). It builds vehicle, dock, and task settings from
  an editable `Scenario` and samples each start pose from the scenario's start
  distribution. It adds no dynamics, observation, reward, or event logic.
- *Scenario provenance.* A scenario now names the task specification as well
  as the vehicle and dock, and its fingerprint includes all three.
- *Outcomes.* Training records and docking tests use the task's termination
  reasons: `success`, `collision`, `jackknife`, `out_of_bounds`, `time_limit`.
- *Backend.* At reconciliation, training and docking tests ran on the 2D
  kinematic backend only. D-013 adds the choice of simulator.
- *Reference route in viewers.* `paths.generators.docking_reference` is the
  environment's reference construction made callable, so the MuJoCo viewer and
  the UI draw the same route the task tracks.

Known limits: the scenario's default start ranges (6–9 m standoff) and the
training step limit (900) differ from the task file's defaults (4 m, 600), so
a run's manifest, not the task fingerprint alone, identifies its conditions.
Reward weights and start ranges are untuned. A 30,000-step run on this
pipeline completed, saved, and reloaded a policy; it is a pipeline check, not
an experiment, and its success rate is not reported as a result.

## D-013 — PPO training framework, simulator choice, and policy bundles

**Date:** 2026-11-13
**Status:** implemented and software-tested; no registered experiment

Requested by the user as the framework for running reinforcement-learning
training through one UI, on either simulator, with exportable results. It is
PPO-only; NMPC is implemented separately and plugs in through one hook.

- *Simulator choice.* `TrailerDockingEnv` takes `backend="2d"` (default,
  kinematic) or `"3d"` (MuJoCo). The simulator protocol's `reset` now accepts
  the articulated start pose both backends already supported. Observation,
  reward, and every terminal event are computed from the shared planar state
  in both cases. **Event parity between the backends is not validated**
  (the open gate of D-008), so 3D runs are engineering checks.
- *Scenario overrides.* Added tractor wheelbase and body width; trailer
  hitch-to-axle length, rear overhang, and body width; maximum steering angle
  and rate; and reverse speed. Footprints, wheel tracks, and neutral semantic
  sites are re-derived and pass the same validation as a YAML configuration;
  a trailer with any overridden dimension becomes the `custom` variant.
  `reverse_speed` changes the fixed reverse target of D-002 for that scenario
  only and is recorded in the scenario; the frozen files are untouched.
- *Domain randomization (proposal: start pose, trailer length, noise).* Start
  pose was already sampled. Trailer length can now be drawn per episode, which
  rebuilds the vehicle and simulator at each reset. Observation noise is
  zero-mean Gaussian on the normalized observation, clipped to its bounds. It
  is **not** a sensor model in physical units; the proposal's perfect-versus-
  noisy-state experiment needs that decision before it is run. The policy
  observation does not include trailer length (open question Q-001).
- *Campaigns.* A campaign repeats a run with seeds `seed`, `seed+1`, ...,
  tests each final policy for a fixed number of episodes from a separate
  evaluation seed (default 100000) on the chosen simulators, and selects the
  best run by success rate, then mean reward, on the first evaluation
  simulator. **Selecting on those test episodes makes them a validation set,
  not a held-out test set**; reported comparisons need separate seeds.
- *Bundles.* The selected policy is exported with its scenario, training
  configuration, evaluation summary, and provenance in one zip. Loading
  rebuilds the scenario and checks its fingerprint; the policy can then run in
  a freshly built 2D or 3D simulator.
- *Metrics.* Docking tests report the proposal's list: success, collision and
  jackknife rates, final errors, maximum articulation, maneuver time, path
  length, steering-rate RMS, and mean controller time per step.
- *Method switch.* `method="nmpc"` skips training and runs the controller
  returned by `controllers.nmpc.make_docking_controller(env)` on the same
  scenarios, seeds, simulators, and metrics. See
  `docs/design/nmpc-integration-handoff.md`.
- *Display.* The control UI is the only window needed: a top-down view for
  both simulators and an embedded offscreen MuJoCo rendering for 3D.

At the time of this decision, hyperparameters were Stable-Baselines3 defaults
except rollout length 1024 and batch 256; the trajectory-state paper (Yan et
al., 2024) does not report its values. At that audit point curriculum, parallel
environments, resume, and TensorBoard were not implemented. D-017 through
D-019 record the later configuration and curriculum work. Evidence here is
software tests plus pipeline runs whose success rates are not results.

### D-013 addendum — changes made after the adversarial audit (2026-11-13)

Three independent audits of this work confirmed defects that were fixed before
merge. The ones that change behaviour or interpretation:

- *Loading files from others.* Policy and bundle loading no longer calls
  Stable-Baselines3's metadata loader, which unpickles objects and could run
  code from a received file. Only the network weights are read
  (`weights_only`), into the default `MlpPolicy` architecture; a checkpoint
  with another architecture is rejected. The observation size recorded in a
  bundle is read from the weights.
- *Unsolvable scenarios are rejected.* `Scenario.build()` refuses a trailer
  that cannot satisfy the complete-containment success rule in its bay (this
  includes the `long` variant in the nominal 6 m bay, open question Q-006),
  both ends of a randomized trailer-length range, a fixed trailer length
  combined with a randomized one, and start ranges whose extremes begin an
  episode collided, out of bounds, or jackknifed.
- *Workspace bound (task change).* The outward out-of-bounds limit was
  `start x + 3.0 m` measured from the tractor rear axle, so a wheelbase of
  about 2.4 m or more started every episode out of bounds. It is now at least
  0.5 m ahead of the tractor nose. For the nominal tractor this is exactly
  the previous bound, so existing 2D results are unaffected.
- *Reference path (task change).* An offset start nearer the bay than the
  entry point (0.75 m outside the opening) used to get a path that doubled
  back out to that point, which a reversing vehicle cannot follow and which
  inflated the progress reward. Such starts now get a direct path. Default
  start ranges (4 m and 6-9 m standoff) are unaffected.
- *Wheel tracks.* Overriding a body width keeps the wheels the same distance
  inside the body sides instead of scaling the track.
- *Selection and failures.* Only complete tests are ranked; a failed run or
  failed test is recorded and the remaining runs still produce a result; the
  campaign manifest exists from the start and is rewritten after every run;
  every test episode is saved; campaign and bundle record the MuJoCo tuning
  whenever any phase ran in 3D; experiment IDs carry the method.
- *Provenance.* Manifests add the resolved PPO hyperparameters, interpreter,
  platform, command line, output checksums, and a hash of uncommitted changes.
  `cli export` records training settings as unknown unless given the run's
  manifest. Training and evaluation seed ranges may not overlap.

Not changed, and still open: bundles reference the base specification files
by path, so a scenario built on non-default files is portable only if those
files travel with it; the per-episode `vehicle_fingerprint` reported by the
task does not cover dimension or limit overrides (the scenario fingerprint
does, and is reported alongside it); a non-zero dock target yaw is not
supported consistently by the reference path and workspace.

## D-014 — Swappable route planners and route-following reward weights

**Date:** 2026-11-13
**Status:** implemented and software-tested; added after the D-013 audits and
not itself independently audited

Requested by the user: the planner should be a basic path-finding algorithm
that can be swapped in the UI, training should reward staying on the planned
route, and the route should be toggleable in the display.

- *Planner registry.* `paths/planners.py` maps a name to a planner.
  `TrailerDockingEnv(planner=...)` and `Scenario.planner` select one; the
  default `entry` is the route the task has always used, so existing behaviour
  is unchanged. The planner is part of the scenario fingerprint.
- *A\* planner.* `astar` searches an 8-connected 0.25 m grid for the trailer's
  docking point, with dock walls grown (as axis-aligned boxes) by the trailer
  half-width plus 0.15 m, shortens the grid path to line-of-sight corners, and
  ends with the straight centreline leg into the bay. With only the bay as an
  obstacle it differs from `entry` mainly for starts beside the bay. It treats
  the docking point as a point robot: it does **not** check tractor clearance,
  articulation, or that a reversing vehicle can follow the route. The
  proposal's requirement that generated paths be simulated and
  collision-checked before use is therefore not met by either planner, and
  Reeds-Shepp or Hybrid A\* remain the optional extensions it names.
- *Reward for staying on the route.* No new reward term was added. The task
  reward already contains the squared lateral and heading deviation from the
  reference path (weights 0.5 and 0.2 in `gymnasium_docking_v1.yaml`). The
  scenario can now override those two weights; an override is recorded in the
  scenario and its fingerprint, while the task fingerprint continues to
  describe the unmodified file.
- *Display.* One toggle shows or hides the route in the top-down view and in
  the embedded 3D picture, for the idle preview and for live runs.

Changing the planner or the weights changes the learning problem, so runs with
different settings are different experimental conditions, not repeats.

## D-015 — Static obstacles in both simulators

**Date:** 2026-11-13
**Status:** implemented and software-tested; added after the D-013 audits and
not itself independently audited; no experiment uses obstacles yet

The proposal's task includes avoiding obstacles as well as dock walls, and the
user asked for them in both simulators.

- *Model.* An obstacle is a rectangle in the dock frame (`core/obstacles.py`):
  centre, length, width, yaw, and height. A scenario holds a list of them;
  they are part of its fingerprint. The default is none, so the frozen task
  and the generated MuJoCo files are unchanged.
- *2D.* `evaluate_task` adds obstacle overlaps to the collision report
  (`trailer:obstacle_1`), using the existing separating-axis test on the
  chassis footprints. An obstacle collision terminates the episode with the
  same penalty as a wall collision.
- *3D.* The scene generator adds each obstacle as a box whose collision
  volume is extruded above both chassis (as for dock walls), so a low box
  cannot be driven over and the planar rule of the 2D task holds. Episode
  events still come from the shared planar check, not from MuJoCo contacts.
- *Planning.* The A* planner treats obstacles like walls. The clearance
  around walls and obstacles is now a cost penalty (factor 8) rather than a
  hard block, so a start that stands inside a clearance zone can still be
  planned; the real geometry remains impassable. Rotated obstacles are covered
  by their bounding boxes. The `entry` planner ignores obstacles.
- *What the policy sees.* Nothing: the observation is path-relative only. A
  policy avoids an obstacle only by tracking a route planned around it. This
  is a deliberate limit, consistent with the proposal's separation of path
  generation from tracking, and it means obstacle scenarios test route
  tracking accuracy rather than learned avoidance.
- *Validation.* A scenario is rejected when an obstacle overlaps the docked
  vehicle or an extreme of the start ranges. An obstacle between a start and
  the dock with the `entry` planner is accepted and simply makes the route
  collide; this is not detected.
- *UI.* Obstacles are entered as text, `x, y, length, width[, yaw[, height]]`
  separated by `;`, and are drawn in the top-down and 3D displays.

Dynamic obstacles remain a stretch goal and are not implemented.

## D-016 — Shared controller contract and straight-path vertical slices

**Date:** 2026-11-19
**Status:** implemented for the 2D compact baseline and integrated with the
shared training/evaluation infrastructure

LQR, NMPC, and PPO use one fixed-reverse Gymnasium action contract: a `(1,)`
`float32` value in `[-1, 1]` representing normalized steering rate. The compact
baseline retains its configured `-0.20 m/s` target and `0.10 s` controller
period. Reference paths are ordered target-to-start, reverse progress decreases
toward zero, and tracking is evaluated at the trailer rear-face docking point.
An explicit path can be supplied independently of reset randomization, while
scenario-selected planners remain the default when no explicit path is given.

`ControllerContext` is the shared classical-controller adapter. LQR and NMPC
may use its physical state, model, path, and tracking fields. The primary PPO
policy is restricted to the normalized Gymnasium observation; privileged-state
PPO would be a separately named experiment. All methods must be paired on the
same path, reset state, vehicle/dock/task/scenario fingerprints, and seed.

The deterministic controller numerically linearizes the verified RK4 plant
about fixed-speed straight reverse motion and solves a discrete Riccati equation
over docking-point lateral error, tractor/trailer heading errors, and steering
angle. The first NMPC uses a 40-step nonlinear horizon, fixed reverse speed,
steering-rate decisions, and steering/articulation constraints. It does not yet
predict collision constraints. Both complete the same straight-path acceptance
scenario from a `0.35 m` lateral and `3 degree` heading offset without collision
or jackknife. This is an engineering integration check, not a controller
comparison or performance result.

### D-016 addendum — shared inference execution (2026-11-19)

`PPOController` now adapts a deterministic saved policy to the same
`Controller` protocol as LQR and NMPC while forwarding only the normalized
observation. The shared evaluator, rather than method-specific wrappers,
constructs `ControllerContext`, validates actions, measures inference time, and
records controller identity and NMPC solve failures. Per-episode NMPC and LQR
factories are created after reset so randomized vehicle geometry is reflected
in their models. LQR is available from the common test CLI and UI; it remains a
diagnostic baseline rather than a primary training method.

## D-017 — Resolved episodes and parameterized learning conditions

**Date:** 2026-11-19
**Status:** implemented and software-tested; no comparative experiment has
been registered

A scenario describes distributions and is therefore insufficient by itself to
prove that two methods saw the same task draw. Each paired evaluation now
resolves geometry randomization, articulated start state, zero initial steering
angle, and the planned reference path once. The immutable resolved episode has
a SHA-256 content fingerprint. The environment replays it without resampling
and refuses a different scenario fingerprint or seed. The comparison runner
uses the same resolved objects across every controller/backend cell and adds
their seed and fingerprint to each episode result.

PPO settings that were previously Stable-Baselines3 defaults are now explicit
`TrainingConfig` fields: learning rate, rollout length, minibatch size, epochs,
discount, GAE factor, policy/value clipping, advantage normalization, entropy
and value coefficients, gradient clipping, target KL, and compute device. The
training CLI exposes these fields and the resolved values remain in the run
manifest. The default network architecture and activation remain fixed; an
architecture study would require a versioned policy-format change.

All existing task reward terms are scenario overrides. Zero is allowed so a
term can be removed in a named ablation. Reward changes alter the task and its
scenario fingerprint; they must not be treated as repeat seeds of another
condition. This work establishes experiment control, not tuned values or
evidence that any setting improves docking.

## D-018 — Versioned controller settings and split ownership

**Date:** 2026-11-21
**Status:** implemented and software-tested; no final comparison run

The classical baselines no longer depend on unnamed Python defaults for an
experimental run. `baseline_controllers_v1.yaml` resolves every LQR and NMPC
weight, horizon, tolerance, and iteration limit under a content fingerprint.
The default values are numerically unchanged from the accepted vertical
slices. CLI tests, campaigns, and formal comparisons can select this file.

`compact_docking_suite_v1.yaml` owns three training seeds, a 20-episode
validation range, and a disjoint 100-episode held-out test range. The suite
loader rejects overlap. Validation may guide tuning and policy selection; the
test split is reserved for the final frozen condition. The formal comparison
writer saves the full scenario, suite, controller configuration, policy
checksum, serialized resolved episodes, per-episode metrics, summary, runtime,
versions, Git state, and caveats under an immutable experiment ID. This makes
the comparison reproducible but does not make an untuned run scientifically
conclusive.

## D-019 — Gated PPO curriculum and policy-only continuation

**Date:** 2026-11-21
**Status:** implemented and software-tested with a tiny run; the configured
full curriculum has not been executed

The first curriculum configuration progresses from aligned straight reverse to
perturbed straight reverse and then randomized starts/trailer length. Each
stage has an explicit budget, full scenario, and minimum validation success
rate. A stage advances only after evaluation on the suite-owned validation
range. Training and validation outputs retain child experiment IDs and episode
fingerprints.

Stage continuation uses the safe weights-only checkpoint loader. Policy
weights transfer, but optimizer moments, rollout buffer, schedules, and
timestep counters restart. This is deliberately called a policy warm start,
not exact resume. Exact optimizer-state resume, parallel environments,
TensorBoard, and curriculum visualization in the desktop UI remain
unimplemented. The default budgets and gates are engineering starting values;
they are not tuned hyperparameters or results.

## D-020 — Predefined curve distributions and controlled PPO reward studies

**Date:** 2026-11-21
**Status:** implemented and software-tested with tiny runs; no configured full
curriculum or reward study has been executed

Phase 5 needs to move beyond aligned straight reversing without conflating
path generation, reward tuning, and final evaluation. Three predefined cubic
path templates (`curve_gentle`, `curve_early`, and `curve_late`) are therefore
registered alongside the existing planners. They share dock-aligned endpoint
tangents and differ only in fixed control-point fractions. A scenario may
sample a finite template set once per episode. The selected planner and sampled
polyline are saved in the resolved episode, so replay does not resample the
curve. These templates are geometric references; they are not evidence of
collision-free or jackknife-free articulated feasibility.

`ppo_curved_curriculum_v1.yaml` uses a short aligned warm-up, one gentle-curve
stage, and a mixed-template stage. Its budgets, start ranges, and gates are
engineering starting values. A full run is required before deciding whether
the straight warm-up is long enough or whether the curve ranges should expand.

Reward tuning uses a separate controlled-study schema. Every condition is
derived from one base scenario and may change only named reward coefficients.
Training seed ownership, PPO settings, path distribution, and validation split
remain fixed. The runner additionally verifies reward-independent physical
episode fingerprints across conditions and saves per-cell metrics and child
experiment provenance. The provided baseline, tracking-heavy, and
articulation-aware rewards are hypotheses to test, not preferred or improved
settings. Validation may guide selection; the held-out test split remains
untouched until one condition is frozen.

## D-021 — Minimal desktop workflow with explicit training inputs

**Date:** 2026-11-22
**Status:** implemented and software-tested; no training result is implied

The desktop window is an operator interface for three tasks: configure and
train one PPO campaign, select and evaluate a saved model, and edit advanced
scenario settings. It no longer presents classical controllers as training
methods or mixes missing policy sources with an implicit baseline.

Every PPO value passed to Stable-Baselines3 and every task reward coefficient
is visible and editable before training. Starting a run validates and applies
the displayed rewards to the scenario, then constructs the same immutable
`TrainingConfig` used by the CLI. Periodic and final checkpoints remain
automatic; the model browser discovers checkpoints from previous application
sessions, while a portable bundle remains the explicit shareable artifact.
This improves experimental control and usability but does not validate any
hyperparameter choice or controller performance.

## D-022 — Version-2 dense trailer-tail tracking reward

**Date:** 2026-11-22
**Status:** implemented and software-tested; learning benefit remains untested

The original `gymnasium-docking-v1` task remains unchanged for reproducibility.
The current PPO task is `gymnasium-docking-v2`. It retains progress, absolute
path error, articulation, control-effort, and terminal terms, and adds change
terms for normalized trailer-tail distance and absolute trailer-heading error.
Tail-distance reduction earns positive reward; an increase uses a configurable
multiplier whose initial value is two. The previous error is initialized at
reset, so an episode receives no artificial first-step improvement.

The initial coefficients (tail improvement 5, deviation multiplier 2, heading
improvement 1) are hypotheses motivated by denser credit assignment. They are
not evidence of faster learning. The asymmetric term changes the optimization
objective and can favor aggressive corrections, so articulation, steering,
and absolute-error terms remain active. It must be evaluated against version 1
with identical training seeds, budgets, scenarios, and validation episodes.

## Compact PPO speed-authority ablation

**Status:** configured and software-checked; training and evaluation pending.

Compare steering-only PPO to steering plus signed target speed in the same
compact kinematic task. Use independent straight and mirrored 30° training
cells, the same alignment/proximity reward, identical observation schema,
and three paired training seed labels per cell. Both arms start from random
weights. The signed arm uses the plant speed limits and the existing
acceleration supervisor. In particular, its reverse-speed ceiling is equal
to the fixed arm's reverse speed. Learning curves and final-checkpoint
evaluation remain separate. The latter replays a frozen 100-start set for
each route and reports paired docking differences per training seed.

The full-size yard speed study remains a separate experiment. A result in
this ablation does not isolate a reward change or establish a benefit on
the yard. See the [runbook](../scripts/README.md#compact-ppo-speed-control-ablation)
for config and output locations.

## Single mixed-route compact PPO speed policy

**Status:** configured; training and evaluation pending.

The active handoff trains one signed-speed checkpoint from scratch with
straight and mirrored 30° episodes in alternating route families. This
retains the compact plant and Gaussian alignment/proximity reward. Evaluate
the same final checkpoint on the straight and 30° frozen sets and show
training curves by route. Older fixed-speed policies are descriptive
references. The paired ablation remains available only with its explicit
configuration.

## D-023 — Obstacle avoidance belongs to the route planner; controllers track and sense

**Date:** 2026-12-03
**Status:** implemented and software-tested; development-level policies and comparisons were added later (D-028 and D-029 addenda)

Obstacle avoidance is split into two layers. The route planner owns it: a new
`hybrid_astar` planner (`paths/kinematic_planner.py`) searches forward and
reverse motion primitives of the tractor-semitrailer kinematic model on a
lattice of docking-point position, trailer yaw, articulation, and gear. Every
expanded pose is checked for whole-body clearance (both chassis, 0.3 m margin)
against dock walls and obstacles with a distance field, and steering and
articulation stay inside configured fractions of the limits, so the returned
route is one the vehicle can drive without contact or jackknife under the
kinematic model. The search runs backward in time from a pose just outside the
bay; reverse travel, gear changes, steering, articulation, and proximity are
costed. Start poses are snapped to a coarse grid and routes are cached. When
the search fails or exceeds its expansion budget the planner falls back to the
existing geometric `astar` route, which carries no driving directions; the
fallback is visible in `info["route_has_directions"]`.

Controllers remain trackers. They receive obstacle information only as a
safety layer: an optional fan of ground-truth range readings per body
(`safety/clearance.py`, `observation.clearance_rays`) and an optional reward
penalty for entering a configured safe distance of an obstacle. This keeps the
learning problem a tracking problem and keeps PPO and NMPC on the same route.

`ReferencePath` now carries an optional driving direction per segment
(-1 reverse, +1 forward). Paths without directions behave exactly as before:
every existing planner, fingerprint, and test is unchanged. On a directed path
the nominal heading of a forward segment is opposite to the path tangent, the
lateral-error sign follows the driving direction, and the tracking projection
is restricted to a window around the previous progress so that a route that
crosses or doubles back on itself is followed in order.

Limitations: the planner is a lattice search, not an optimal or complete
planner; it can fail for starts that need a near-U-turn; cached routes are
shared by nearby starts, so the route begins within a tolerance of the vehicle
rather than exactly at it; the range fan is ground truth, not a sensor model.

## D-024 — Maneuver task variant: forward/reverse speed authority (separate from D-002)

**Date:** 2026-12-03
**Status:** implemented and software-tested; exploratory training only

A third action mode, `maneuver`, gives the controller two normalized actions:
steering rate and target speed, scaled by the forward or reverse speed limit.
The plant's acceleration limit still applies, so the vehicle must slow and
stop to change direction. The observation adds the route's driving direction
at the vehicle and the normalized distance to the next gear change, followed
by the range readings when enabled.

This is a separately named experiment. It does not replace the fixed
reverse-speed, steering-rate-only interface of the primary PPO-versus-NMPC
comparison (D-002). A one-action controller is rejected with an explicit
error on a maneuver scenario. (Superseded the same day by D-029: the LQR and
NMPC factories now return two-action controllers for maneuver scenarios.)

New optional reward terms, all zero-weighted unless a task file sets them, so
existing tasks are unchanged: `articulation_soft` (quadratic in the excess
over the soft articulation threshold, normalized by the soft-to-hard span),
`clearance` (quadratic in the intrusion into `clearance_safe_distance` of an
obstacle; dock walls are excluded because docking requires approaching them),
`wrong_direction` (speed against the route's gear), and `speed_change`
(squared change of the normalized speed command).

## D-025 — Full-size vehicle and service-center yard selected for the maneuver study

**Date:** 2026-12-03
**Status:** selected for the maneuver study only

At the user's direction the maneuver/obstacle study uses realistic dimensions:
`full-size-semitrailer-v1` in `service-center-dock-v1`. This is an explicit,
recorded selection for the scenarios `yard_maneuver_*_v1`; the compact
`compact-semitrailer-v1` baseline of the frozen cross-team specification is
not replaced and remains the vehicle of the primary comparison. The full-size
parameters are engineering-plausible configuration values, not measurements
of a specific vehicle, and the 2D model is kinematic (no tire slip, mass, or
actuator dynamics beyond rate and acceleration limits).

## D-026 — Per-episode obstacle layouts with a held-out split

**Date:** 2026-12-03
**Status:** implemented and software-tested

A scenario may list `obstacle_layouts`; each episode draws one with the
episode seed, before the start pose is sampled. Every layout is validated at
build time against the dock target and the start ranges. Resolved episodes
freeze the layout index and the route's driving directions. Both fields are
serialized only when used, so fingerprints of existing scenarios and episodes
are unchanged. `yard_maneuver_train_*_v1` holds six training layouts
(including an empty yard) and `yard_maneuver_heldout_*_v1` four different
layouts used only for evaluation. The held-out layouts must not be used for
reward or hyperparameter selection beyond the reported study; a further
untouched set is needed for any final claim.

## D-027 — Desktop interface theme

**Date:** 2026-12-03
**Status:** implemented; not a methods change

The Tk control interface gained a light/dark theme (`ui/theme.py`), a header
describing the loaded scenario, and a route-display toggle. Behavior of
training, evaluation, and recorded outputs is unchanged.

### D-023 addendum — commitment to the next leg at a gear change (2026-12-03)

The first maneuver training runs exposed an implementation defect, not a
controller property. At a change of direction the finished leg and the next
leg leave the cusp side by side, and the windowed nearest-point projection
could fall back onto the finished leg. The reported route direction then
alternated every few steps and no controller could complete a gear change; a
constant-speed scripted drive oscillated at the first cusp for a whole
episode. The task now commits the vehicle to the next leg once its progress is
within 0.5 m (`CUSP_TOLERANCE`) of a cusp: the projection is limited to the
route beyond that cusp for the rest of the episode
(`ReferencePath.nearest(max_progress=...)`). Regression tests cover the path
projection and a drive through a gear change. All maneuver runs made before
this fix are invalid implementation runs (see `research/experiment_log.md`).

### D-024 addendum — bounded lateral penalty (2026-12-03)

`reward.lateral_error_saturation` (optional, default off) caps the normalized
lateral error counted by the lateral penalty. Rollouts of the first maneuver
policies showed episode lateral penalties in the hundreds against a maximum
progress reward near 100 and failure penalties of 100, with standing still
costing only the time term (15 per episode); the policies converged to
near-zero speed. Variants E–H bound the lateral term and rebalance progress,
time, and failure terms. These are reasoned corrections under test, not
validated settings.

## D-028 — Saved training presets, remembered session, and named obstacle layouts

**Date:** 2026-12-03
**Status:** implemented; logic tested headless and with a never-shown window

At the user's request the desktop interface keeps training inputs across
restarts. A preset (`ui/presets.py`, YAML under `configs/training/presets/`)
stores the whole scenario, the run settings including the training seed, the
PPO settings, the reward fields of the training form, and the evaluation
episode count and seed. The Train tab has a preset selector and a
"Save as" button; presets live in the repository so they can be committed and
shared. Independently, the form and scenario are written to
`~/.trailer_docking/last_session.yaml` (override:
`TRAILER_DOCKING_STATE_DIR`) on close and when training starts, and restored
at the next start unless `--scenario` is given.

`configs/obstacles/yard_layouts_v1.yaml` names ten obstacle layouts for the
full-size yard (six used in training, four held out, each tagged with its
split). The scenario tab's Layout selector applies one as the scenario's fixed
obstacles and draws it. A preset records inputs only; it is not evidence that
its settings work, and choosing a held-out layout for a demonstration does not
make a policy's behaviour on it a held-out result unless the policy never
trained on it.

## D-029 — Classical controllers on the maneuver task, one route and one set of constants

**Date:** 2026-12-03
**Status:** implemented and software-tested; settings chosen on eight episodes, speed weight later tuned on 40 (addendum)

At the user's direction NMPC and LQR run on the maneuver task so that the
planned route and every plant constant are shared one-to-one with PPO. This
extends work on the NMPC side of the team split and should be reviewed by its
owner; the fixed-speed controllers and the integration hook are unchanged.

Shared by construction: the route (one planner call per episode; frozen in
resolved episodes together with the start pose and obstacle layout), vehicle
geometry, steering/steering-rate/articulation/speed/acceleration limits, the
0.1 s controller period, the two-action interface, and all task events. No
method has constants of its own for the plant.

Method-specific, and therefore the documented asymmetries: PPO sees the
normalized observation (with range readings only in the variants that enable them; the shipped variant Q does not) and is trained with a reward;
NMPC and LQR see the full state and the route, use a prediction model equal
to the 2D plant's kinematics, and ignore obstacles entirely (no constraints,
no range readings), relying on the route having been planned around them.
NMPC and LQR follow a hand-specified reference speed law
(`leg_reference_speed`: 60 % of the speed limit for the driving direction,
slowing to the end of each leg at half the acceleration limit); PPO chooses
its speed freely. "Training" does not apply to NMPC or LQR: they are run, not
trained, so the comparable quantity is evaluation on the same episodes.

`ManeuverNMPCController`: state adds longitudinal speed; inputs are steering
rate and acceleration; costs are the baseline NMPC weights plus speed
tracking (2.0), acceleration (0.05), and a soft penalty (200) on predicted
articulation beyond the soft threshold. With the baseline 40-step horizon it
stopped short on four of eight training-layout episodes (seeds 2000-2007):
with a 4 s lookahead, continuing to reverse looked worse than stopping. An
80-step horizon docked all eight, so `maneuver_controllers_v1.yaml` differs
from the baseline file only in that value. Those eight episodes were used for
this choice and are not evaluation evidence.

`ManeuverLQRController`: the existing error-state LQR with one gain per
driving direction and the shared speed law. It has no constraint handling;
on the same eight episodes it docked four and jackknifed on four. It is kept
as an unconstrained linear reference, not tuned further.

### D-023 addendum 2 — projection limited to the leg being driven (2026-12-04)

A second defect of the same family surfaced once policies drove fast toward a
gear change. The commitment above bounded the projection only from behind.
When the leg after a cusp retraces the ground of the leg before it (reverse,
pull forward along the same line, reverse again), a vehicle still several
metres short of the cusp could be located on the following leg. Traces showed
route progress jumping about 4 m in one step, which paid progress reward for
skipping the gear change and left the vehicle driving against the reported
direction until it stalled. The projection is now limited to the leg being
driven, between the cusp last reached and the next one
(`ReferencePath.nearest(min_progress=...)`), and cusps are committed one at a
time. A regression test drives at full speed through gear changes and bounds
the progress gained per step. Every maneuver result obtained before this fix
on a route with gear changes is superseded (see `research/experiment_log.md`).

### D-024 addendum 2 — metric observation scales and stall cut-off (2026-12-04)

Two optional task settings were added after diagnosing policies that reached
the dock but missed the pose tolerance:

- `observation.lateral_scale` and `observation.distance_scale` (metres mapped
  to 1). The default normalization divides lateral errors by the bay width
  and preview points and distances by the route length. On 50-100 m yard
  routes a 0.2 m docking error then appears as about 0.05 and a preview point
  2 m ahead as about 0.03. The yard variants K, L and M use 1 m and 10 m.
  The observation layout and size are unchanged; default task files are
  unaffected.
- `episode.stall_steps`. Policies that missed the lateral tolerance hovered in
  front of the dock wall until the 1500-step limit, so most training samples
  were spent standing. With the setting, an episode ends as a time limit
  (`info["stalled"]`) after that many control steps without 0.05 m of new
  route progress; K, L and M use 150 steps (15 s). The outcome class of such
  an episode is unchanged (time limit, a failure); for evaluation it only
  shortens episodes that could no longer succeed. It applies equally to PPO,
  NMPC and LQR on those task files.

These are corrections motivated by observed failures; their effect is
reported in the experiment log, not assumed.

### D-028 addendum — shipped preset for the yard maneuver study (2026-12-04)

`configs/training/presets/yard_maneuver_ppo_reward_l.yaml` (since removed; see addendum 2) stored the inputs of study 7: scenario `yard_maneuver_train_l_v1`, 2,000,000 timesteps, three
independent runs from training seed 0, a 1500-step episode limit, and PPO
learning rate 3e-4, 2048 rollout steps, batch 256, gamma 0.995, entropy 0.0.
Reward variant L was chosen because it was the only variant among K, L and M
that produced docking policies in study 5, and after the projection fix two
of its three seeds reached 90 % and 92 % success on the frozen training
episodes (72 % and 60 % on held-out layouts); the third seed did not learn.
Three runs are preset so that the campaign's validation test can select
among seeds. The numbers come from episodes that were also used during
development; they justify the preset as a starting point, not as a tuned or
validated optimum. See `research/experiment_log.md`.


### D-029 addendum — maneuver NMPC speed weight raised to 600 (2026-12-04)

The maneuver NMPC stopped when a reverse leg began off the route, because
its speed-tracking weight (2) was small against the position weight (20)
and reversing first increases the tracking error. On 40 tuning episodes the
weights 2, 30, 100, 300, 600 and 1000 (experiment `20261204-1257_nmpc_maneuver-speed-weight-tuning`) gave 27, 29, 31, 35, 40 and 40
successes; 600 was adopted (`MANEUVER_SPEED_WEIGHT`). On the 200-episode
baseline NMPC went from 159/167 to 198/195 successes. The value was tuned on
training-layout episodes separate from every evaluation set. This changes
code in the NMPC owner's area and needs their review. Every earlier
maneuver NMPC number used weight 2.

### D-024 addendum 3 — variants N, P, Q, R and the optional stall penalty (2026-12-04)

- `reward.stall` (default 0) charges a penalty once when the stall cut-off
  ends an episode. It was added to test whether non-learning seeds were
  settling into standing still; with 50 it made all five seeds fail
  (variant R). It remains as an off-by-default option with a test.
- Variant N adds fourteen generated training layouts to the six of L.
  Variant P removes the range readings and clearance penalty. Variant Q
  combines both.
- Five evaluation-only scenarios (`yard_maneuver_gen_*`) define zero-shot
  shifts: new layouts, shorter and longer trailer, narrower bay, wider
  starts. They must not be used for training or tuning.

### D-028 addendum 2 — shipped preset changed to variant Q (2026-12-04)

The user asked that the PPO be generalizable. The study-7 preset (variant L)
gave a policy that held only 69-82 % under the zero-shot shifts. The preset
is now `yard_maneuver_ppo_generalizing.yaml`: variant Q, three runs from
seed 0, 2,000,000 steps, entropy 0.0. It was chosen for the highest
generalization total of the policies tested (484 of 500, NMPC 480), 98.5 %
on both baseline splits, and no collisions there (one in the wide-start generalization case). Its three seeds gave 98.5 %,
about 74 % and 0 %; the preset relies on the campaign's validation test to
pick among runs. The entropy bonus and the curriculum were not adopted:
neither reduced the share of non-learning seeds.

### D-029 addendum 2 — maneuver NMPC plans from its commanded speed; yaw continuity (2026-12-04)

Two defects found in an audit of the maneuver NMPC were fixed.

- The controller took the measured longitudinal speed as its initial speed
  state and commanded the planned speed one period ahead, so each command was
  within one period's acceleration of the measured speed. The 2D plant
  reaches a commanded speed at its acceleration limit, but the MuJoCo drive
  is a velocity servo that responds weakly to so small an error, and the
  controller stalled at gear changes there. It now carries its last commanded
  target speed as the speed state (the measured speed on the first step and after a failed solve). On the 40 tuning episodes of
  `20261204-1257_nmpc_maneuver-speed-weight-tuning` the 2D outcomes and step
  counts were unchanged (40 of 40). In MuJoCo the two demonstration episodes
  it had failed now dock (seen in the recording runs; no metrics file was saved); that is two episodes, not an evaluation. After a failed solve the controller commands a stop and resumes from the measured speed.
- The articulation bounds are written on the plain difference of tractor and
  trailer yaw. With the two wrapped yaws on opposite sides of +/-pi the
  initial state violated the bounds and every solve failed. The trailer yaw
  passed to the solver is now taken on the tractor's branch. The fixed-speed
  NMPC received the same change.

The baseline and generalization packages (`20261204-1117`, `20261204-1451`)
were produced before these changes. The tuning set reproduced exactly, but
those two packages were not re-run.

Still open from the same audit: the maneuver speed, acceleration and
soft-articulation weights and the 0.6 cruise fraction are module constants,
not fields of `configs/controllers/maneuver_controllers_v1.yaml`, so they are
absent from the controller fingerprint; the same file identifier covers the
runs with speed weight 2 and 600.

### D-024 addendum 4 — stalls and planner fallbacks recorded; stall releases potentials (2026-12-04)

- `EpisodeResult` and the evaluation summary now carry `stalled` and
  `planner_fallback`. Before this, a stall cut-off was reported as
  `time_limit` and a failed kinematic plan (which silently returns the
  geometric route) was reported under the requested planner name. In the
  baseline package 95 % of `time_limit` rows ended before the step limit and
  are therefore stall cut-offs; that package does not have the new columns.
- The stall cut-off is now decided before the reward, so the end-of-episode
  release of the dock-proximity and rig-alignment potentials also applies to
  a stalled episode. No shipped task file combines the stall cut-off with
  those terms, so no recorded result is affected.

## D-030 — Variant S: wide start headings, harder layouts, and a three-way layout split

**Date:** 2026-12-04
**Status:** used; test split spent (see the addendum below)

At the user's direction the maneuver study gains a harder distribution.
Task file `service_center_maneuver_s_v1.yaml` is variant P with a 2500-step
limit. Starts are drawn from standoff 26-42 m, lateral +/-14 m, trailer yaw
+/-1.6 rad (variant P and Q use 12-25 m, +/-6 m, +/-0.3 rad). Layouts have
two to five mid-yard obstacles at any orientation, 16-36 m out from the dock and 4-16 m to either side of its axis,
and optionally a parked trailer on either side of the bay. A generated
layout is kept only if every sampled start is collision-free and the
kinematic planner routes at least nine of ten sampled starts, so layouts the
planner cannot handle are excluded by construction and the results say
nothing about them.

The layouts are split three ways with separate generator seeds:
`yard_maneuver_train_s_v1` (24 layouts), `yard_maneuver_val_s_v1` (8) and
`yard_maneuver_test_s_v1` (12). Validation is for choosing seeds, checkpoints
and settings. The test file is to be run once after those choices are frozen.
Pairing these layouts with the original start box was dropped: its starts lie where the new obstacles are, so the scenario is refused as starting in collision. This
split answers an audit finding that the earlier comparison packages had no
untouched test set: their evaluation seeds also selected the training
variant, the preset and the NMPC weight.

The generator is `runs/improve1/scripts/make_hard.py` (ignored folder); the
scenario files it wrote are the record.

### D-030 addendum — selection protocol used, and the test split is spent (2026-12-05)

The variant-S study (`20261204-1905_comparison_yard-maneuver-hard-layouts`) froze its choices on the validation layouts
and then ran the test file once (episode seed 850000). Frozen: the single
checkpoint with the highest validation success over every scored checkpoint
of every arm; the final checkpoint of each curriculum seed regardless of its
score; the shipped Q policy without further training; NMPC and LQR unchanged.
`yard_maneuver_test_s_v1` must not be used for any later choice. Further
work on this distribution needs newly generated test layouts.

## D-031 — Optional PPO training settings: parallel copies, learning-rate decay, reward normalization

**Date:** 2026-12-04
**Status:** implemented and tested; did not stabilise training (see the experiment log)

At the user's direction the five weaknesses identified in the maneuver PPO
training were each given a setting. All default to the previous behaviour, so
earlier packages stay reproducible.

- `n_envs`: several environment copies collect each rollout. Copy `i` is
  seeded `seed + i`; runs meant to be independent therefore need seeds at
  least `n_envs` apart, and the evaluation-seed overlap guard accounts for
  the copies. Only copy 0 feeds the live display callbacks.
- `learning_rate_final_fraction`: linear decay of the learning rate to this
  fraction of its initial value.
- `normalize_reward`: Stable-Baselines3 `VecNormalize` on rewards only, with
  the run's discount. Its default clipping of normalized rewards to +/-10
  applies. Logged episode returns and all reward terms are the unnormalized
  task rewards. The statistics are training-only; a policy needs none of
  them at evaluation.
- The existing `target_kl` covers update-size control.
- A warm start restarts the optimizer, the schedules and the normalization
  statistics.

Settings used as "new settings" in the experiment log: 8 copies, 256 steps
per copy, batch 256, learning rate 3e-4 decaying to 10 %, target KL 0.03,
normalized rewards, discount 0.995. They follow common PPO practice
(Engstrom et al. 2020; Andrychowicz et al. 2020; Huang et al. 2022, each
checked at abstract or page level only) and were not tuned.

## D-032 — Measurement noise on the shared state, and an optional fixed-gain observer

**Date:** 2026-12-05
**Status:** implemented and tested in 2D and MuJoCo; sweeps run in 2D only

At the user's direction ("especially noise") the scenario randomization gains
`measurement_noise: [position m, heading rad, articulation rad]`: zero-mean
Gaussian noise added every control step to the measured tractor position,
tractor heading and articulation angle. The noisy values are turned back into
a rigid vehicle state. **Every method is given that same measured state**:
the PPO observation, including route-relative errors, docking errors and
range readings, is rebuilt from it, and LQR and NMPC receive it through the
controller context. Task events, rewards and metrics use the true state.
Speed, yaw rates, steering angle and steering rate are passed without noise,
and which leg of a route with direction changes is being driven is decided
from the true state. The older `observation_noise_std`, noise in normalized
observation units that only the policy saw, is unchanged and is not a sensor
model.

`measurement_filter_gain` strictly between 0 and 1 puts a fixed-gain observer
in front of every method: the previous estimate is advanced with the
kinematic model, using the change in measured speed and steering angle as
input, and moved that fraction of the way to the new measurement. The
observer uses the scenario's vehicle geometry. It exists so that the
model-based controllers are not compared on raw measurements, which published
reversing systems do not use (Ljungqvist et al. 2019; Kayacan et al. 2015,
abstract level). It is deliberately simple; it is not an EKF.

Not modelled: bias, latency, dropouts, correlated noise, noisy speed or
steering. Only articulation-angle accuracy has a sourced magnitude
(about 0.1-0.7 degrees, Suzuki et al. 2021, a dump truck, abstract only).

## D-033 — Variants T, U and V

**Date:** 2026-12-05
**Status:** scenario files generated and used once each

- **T** (`service_center_maneuver_t_v1.yaml`): variant S with a stall penalty
  of 50. Training files `yard_maneuver_train_{t1,t2,t}_v1` use the S training
  layouts with trailer start yaw limited to +/-0.4, +/-1.0 and +/-1.6 rad, for
  a staged curriculum. Evaluation of T-trained policies uses the S validation
  and test files, whose events are the same.
- **U** (`yard_maneuver_train_u_v1`): the variant-Q training layouts with the
  trailer hitch-to-axle length drawn from 7-11 m and measurement noise of
  0.10 m and 0.5 degrees.
- **V**: task file `service_center_maneuver_v_v1.yaml` is P with eight
  clearance rays; scenario files `yard_maneuver_train_v_v1` and
  `yard_maneuver_heldout_v_v1` set `observation_mode: goal_only`, which
  zeroes the route features of the observation, on the Q training and P
  held-out layouts.

These are study inputs. The generators are `make_t.py` and `make_uv.py` under
the ignored `runs/improve1/scripts/`; the scenario files are the record.

## D-034 — Approach-speed reward term, variant W, and a lower warm-start learning rate

**Date:** 2026-12-05
**Status:** implemented; one study (`20261205-1135_ppo_maneuver-finetune-stability`)

- **Approach-speed term (optional, off by default).** Reward keys
  `approach_speed`, `approach_speed_floor` and `approach_speed_distance`
  penalize the squared speed excess over an envelope that falls linearly from
  the speed limit of the direction of travel, at `approach_speed_distance`
  from the docking point, to the floor at it. The success condition is not
  changed, so results stay comparable with every other variant.
- **Variant W** (`service_center_maneuver_w_v1.yaml`,
  `yard_maneuver_train_w_v1`): variant P / Q with that term at weight 2.0,
  floor 0.3 m/s, distance 4 m. Untuned. In the one study it neither slowed
  the arrival much nor prevented degradation; it is kept as a record, not as
  a recommended setting.
- **Warm starts use learning rate 3e-5 from now on**, ten times below the
  value used so far. Reason: continuing the Q policy on its own task at 3e-4
  degraded it (finals 93 / 42 / 42 of 100) while 3e-5 kept twelve of twelve
  checkpoints at 98-100, and on variant S final checkpoints rose from
  58 / 18 / 39 to 91 / 81 / 88. One value tried, chosen beforehand; it does
  not help on variant U. Training from scratch is unaffected by this
  decision.

## D-035 — Final maneuver PPO policy and second test set

**Date:** 2026-12-05
**Status:** decided; evidence `20261205-1837_comparison_maneuver-final-test`

- **Selected policy:** the final checkpoint of the low-rate warm start on
  variant S, seed 0 (`ppo-s-low-rate-s0_final`, SHA-256 `4ea4fa54...`, full
  value in the package's `frozen_choice.txt`). Rule: highest variant-S
  validation success, ties by held-out P, then final over intermediate
  checkpoint. It tied at 91 with the D-030 pick and won on held-out P by one
  episode (100 against 99).
- **Second variant-S test set** `yard_maneuver_test2_s_v1` (12 new layouts,
  generator seed 31004, episode seed 860000), run once after the choice was
  frozen. It is spent.
- **Shipped (same day).** The selected policy is tracked as the bundle
  `models/yard_maneuver_ppo_selected.dockpolicy.zip` (about 0.2 MB,
  provenance in `models/README.md`). A second preset, *Yard maneuver PPO
  (hard layouts, fine-tune)*, records the stage that produced it, and the
  UI's portable-model dialog opens in `models/`. The first-stage preset is
  kept because the second stage starts from its result.

## D-036 — Feature ladder as a second track in the same branch

**Date:** 2026-12-08
**Status:** decided; evidence `20261208-1410_comparison_maneuver-feature-ladder`

- **Why.** The maneuver work departs from the proposal's control setup in
  several ways at once. To show what each departure is worth, the additions
  are removed and restored one at a time on the same full-size yard, in the
  same branch, with a policy and results for every step and every method.
- **Rungs.** B0 fixed reverse speed, predefined `entry` path, original yard
  reward, no obstacles; B0r redesigned reward; B1 speed action; B2 planned
  routes; B3 obstacle layouts in training (earlier variant-Q policy); B4
  hard layouts by low-rate fine-tune (policy of D-035). B0r was added after
  B0 failed to learn, to separate the reward from the speed action; this
  was decided before any test run.
- **Selection.** Three seeds per trained rung; the final checkpoint of the
  seed with the highest validation success (seed 890000, own configuration,
  open yard), ties by lowest seed. Choices and checksums were frozen before
  the single test run (seed 900000, now spent).
- **Predefined path.** `entry`, chosen over `curve_gentle` on a 20-episode
  pilot with classical controllers only.
- **Shipped.** One bundle per rung in `models/`, each holding its scenario,
  training settings and test results, and one preset per trained rung. The
  UI lists the bundles and shows the stored results.
- **Not changed.** The compact-vehicle baseline of the proposal is still a
  separate, unfinished comparison; the ladder does not replace it.

## D-037 — Shared forty-door campus and first multi-rig scene

**Date:** 2026-12-11
**Status:** implemented and smoke-tested

The single-rig Gymnasium entry point uses the full-size plant, same campus
layout and poses as MuJoCo, and Hybrid A* planned references. The assigned
bay walls use the existing MuJoCo footprints. This resolves the discrepancy
with the synthetic facade in the legacy 20-door Gymnasium task. The default
campus reward and maneuver action are initial settings for environment
development. Policy, reward, and scenario-distribution studies are pending.

The fleet shares one MuJoCo clock, namespaces each rig's actuators and
semantic frames, and stops the run on contact. Each route is planned against
the campus and the walls of the assigned bays. The two-rig run to Doors 10
and 30 and the three-rig run to Doors 06, 10 and 30 docked from aligned
starts in headless smoke tests. The regression suite
exercises forced physical contact. Yielding, conflict scheduling, mixed
traffic, and broader controller validation remain open.
