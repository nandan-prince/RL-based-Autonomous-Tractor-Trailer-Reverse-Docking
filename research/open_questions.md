# Open research questions

These are questions to investigate after the nominal 2D controllers and shared
evaluation pipeline work. They are not established contributions or mandatory
experiments.

## Q-001 — Geometry generalization

Can one trajectory-relative PPO policy generalize across held-out
hitch-to-trailer-axle distances, or does reliable performance require
geometry-conditioned observations or retraining? Compare this fairly with NMPC
using correct and deliberately mismatched model parameters.

## Q-002 — Steering-rate sensitivity

How sensitive are PPO and NMPC performance, smoothness, and feasibility to the
project-selected `0.3 rad/s` steering-rate limit? This value is not inherited
from the two core papers and should be treated as a controlled sensitivity
factor before drawing broad conclusions.

## Q-003 — Simulation-to-simulation transfer

Direct low-speed forward and reverse trajectory checks now align the verified
2D kinematic plant with MuJoCo within explicit test tolerances, and the 2D task
events are implemented. Which remaining
differences—actuator response, wheel contact, slip, hitch behavior, or
numerical timing—most affect zero-shot controller transfer? Investigate only
after the same collision, safety, docking-event, observation, and controller
interfaces are applied to MuJoCo and pass parity checks.

## Q-004 — Limit checks against a physical plant

`state_limit_violations` defaults to a `1e-12` tolerance, which suits the
exact 2D plant. In MuJoCo, with every command inside its limit, measured
steering angle overshoots `0.50 rad` by about `0.001 rad`, measured steering
rate reached `0.349 rad/s` against `0.30`, and measured speed `0.214 m/s`
against `0.20`. The function now accepts a `MeasurementTolerance`, and the
MuJoCo backend publishes `MUJOCO_MEASUREMENT_TOLERANCE`. Still to decide: the
environment-level rule, that is whether termination uses measured state with
a per-backend tolerance or only commanded quantities, so that 2D and MuJoCo
episodes end under the same conditions.

## Q-007 — Steered front wheels outside the collision footprint

Collision is defined on the chassis footprints in both simulators. At full
steering lock the inner front wheel of the nominal vehicle extends about
`0.11 m` beyond the body side, so that corner can overlap a dock wall with no
collision reported. It only matters when the tractor itself is beside or
inside the bay. Decide whether to accept this, widen the tractor footprint, or
add the steered wheels to the planar collision test.

## Q-005 — Rigid pitch coupling at the hitch

The version-1 hitch is yaw-only and there is no suspension, so tractor and
trailer form one body in pitch resting on three axles. Axle loads are then set
by contact compliance rather than by a fifth-wheel load path; a static estimate
puts roughly 30 % of total weight on the front axle instead of only its share
of the tractor. This did not visibly affect the planar kinematics at
`0.2 m/s`, but it changes steering and traction loads and should be revisited
before any dynamics-sensitive transfer claim.

## Q-006 — Long trailer and the nominal bay

With the docking point at `x = 0.25 m`, the `long` variant's front face is at
`x = 6.75 m`, outside the `6.0 m` bay, so the "complete trailer inside bay"
success rule cannot be met. The conformance check only evaluates the nominal
variant. Decide on a deeper bay, a variant-specific rule, or dropping the rule
for length-generalization experiments.

Since 2026-11-13 the scenario layer used for training and docking tests
rejects a trailer that cannot meet the rule in its bay, so the `long` variant
requires a scenario with a deeper bay there. The underlying decision for the
frozen task and the conformance check is still open.

## Q-008 — MuJoCo tuning provenance

The vehicle YAML fingerprints geometry, limits, timing, masses, friction, and
actuator force limits, but not `MujocoTuning` gains, damping, armature, contact
width, solver choices, or rear-differential setting. Before reported MuJoCo
experiments, decide whether to introduce a new configuration schema or require
the experiment runner to serialize the complete resolved tuning object into
every manifest. Git revision alone is reproducible but makes controlled tuning
studies and configuration comparison less explicit.

## Q-009 — NMPC collision constraints and path curvature

The initial NMPC vertical slice enforces steering, steering-rate, and
articulation constraints but relies on the environment to detect collision. It
has only been accepted on an explicit straight reference. Before calling it a
docking baseline, add footprint/clearance constraints or a defensible smooth
approximation, validate curved references, and define solver-failure handling
for reported experiments.

## Open-bay PPO warm-up

Does removing dock-wall termination give PPO enough experience to stabilize
reverse motion? Compare the walled and painted-bay runs with matched
scenarios, reward weights, PPO settings, seeds, and budgets. Record docking
success, distance traveled before termination, articulation, and the
distribution of failure outcomes. Stable reversing and line tracking under
small start perturbations remain separate milestones before tightening
docking tolerances or restoring physical clearance constraints.

## Q-010 — Maneuver variant: what the route planner leaves for the controller

With a kinematically planned forward/reverse route (D-023) and speed authority
(D-024), how much of obstacle avoidance and jackknife prevention is still
decided by the controller's reward and observation? Compare reward variants
with and without the clearance and soft-articulation terms on training and
held-out obstacle layouts with matched seeds and budgets. Separately measure
how often the planner falls back to the geometric route over the start
distribution, since a fallback route carries no driving directions and is not
verified drivable. NMPC support for directed routes and speed authority is
needed before any PPO-versus-NMPC statement about this variant. Update 2026-12-04: D-029 added that support; the fallback rate is still unmeasured.

## Q-011 — Seed sensitivity and layout generalization of the maneuver PPO

Study 7 (`research/experiment_log.md`): with identical settings, two training
seeds reach about 90 % success on training obstacle layouts and one reaches
0 %. On held-out layouts the two successful policies drop to 72 % and 60 %,
one of them through collisions and time limits in about equal numbers, while NMPC on the same episodes drops
from 92 % to 66 % through stalls. Open: how many seeds fail at this budget;
whether held-out failures come from unseen routes (planner outputs with
different gear-change patterns) or from the range readings; and whether the
PPO–NMPC ordering survives fresh evaluation seeds and more than 50 episodes.
Candidate observation only; not checked against the literature.


Update 2026-12-04: over 19 from-scratch seeds on four task variants, 6 ended
at 0-1 % success, and neither a stall penalty, an entropy bonus, nor a gated
curriculum removed the problem (`research/experiment_log.md`). Non-learning
seeds resemble learning ones for the first 250k steps and then never reach
the dock. Untested: several parallel environments, a larger initial action
spread, and restarting runs that show no success by a fixed step count.
Removing the range readings did not reduce generalization (the best
zero-shot policy has none), which suggests the readings are not what the
successful policies rely on; this has not been isolated on matched seeds.

## Q-012 — Start-join tolerance of the kinematic planner

The planner accepts a route whose end differs from the start pose by up to
0.2 rad of trailer yaw. For the full-size trailer this moves the docking
point by up to about 2.6 m, and when the route begins with a forward link
the error appears as a heading kink at the first gear change. The maneuver
NMPC stalled there until its speed weight was raised; PPO policies learned
to absorb it. Tightening the tolerance would change every route and
invalidate trained policies, so it was not changed. Open: how planner
success rate and search time respond to a tighter tolerance, and whether
tracking results improve for all methods.

Update 2026-12-04 (audit): the dead seeds share a signature in the six
logged training runs: no success in the first 400,000 steps for any seed,
learners break out between 400,000 and 600,000, and dead seeds stay near
40 % jackknife and 60 % stall cut-off. Training uses one environment, no
observation or reward normalization and a 64x64 network. Hypotheses, none
tested: too few decorrelated episodes per update with a single environment;
standing still being a local optimum because a stall cut-off costs less than
a jackknife and is bootstrapped through as a truncation; value targets of
order 100 without normalization. The entropy bonus was observed to leave the
action standard deviation above 1 in six of seven checkpoints read.

## Q-013 — No untouched test set, and best-seed PPO against a single NMPC

The comparison packages of 2026-12-04 are development evidence. Their
evaluation seeds also chose the training variant, the shipped preset and the
NMPC speed weight, and "PPO level with NMPC" compares the best PPO seed with
one NMPC: over the 19 from-scratch seeds, mean held-out success is about
49 % against 97.5 % for NMPC. On held-out episodes drawn with the same seeds, the best PPO
policy and NMPC differ on 5 against 3 held-out episodes, which does not
separate them. Maneuver time is confounded: NMPC and LQR follow a hand-set
cruise of 0.6 of the speed limit while PPO may use all of it. The campaign
runner also picks its best run by success on training layouts. Open: a
frozen protocol with validation layouts for selection, a test set run once
(D-030 provides the layout split), every seed reported with intervals, time
compared at a matched cruise speed, and selection moved to validation
layouts.

Update 2026-12-05: the variant-S study (`20261204-1905_comparison_yard-maneuver-hard-layouts`) supplies a validation/test
split, a test set run once, all seeds and Wilson intervals, and the
robustness package supplies time at a matched cruise speed. Still open:
selection inside the campaign runner, more than three seeds per arm, and a
fresh test split now that this one is spent.

## Q-014 — PPO fails at the final alignment, and success does not require stopping

Three times on 2026-12-04/05 a working PPO policy was destroyed by further
training (warm starts on variant S with either set of training settings, and
continued training on variant U). In most failed checkpoints the vehicle
still drives the route and then hits the rear wall about 0.6 m past the
docking point (97.5 % of collisions in the collapsed variant-S checkpoints;
one variant-U seed instead stopped reaching the dock). At contact about two
thirds are outside the lateral or heading tolerance. Two properties of the
task could make this a cliff: success is credited on entering the tolerance box at
any speed, and the one policy traced (30 episodes) crosses it at the 1 m/s limit with
6 cm mean lateral error against a 20 cm tolerance; and a miss by a few
centimetres turns the success reward of +150 into a collision 0.6 s later.

Open: (a) a success condition that requires near-zero speed, as a separately
named task variant, re-running all three methods, since NMPC and LQR are
also credited while moving at about 0.5 m/s; (b) reward terms or a braking
zone that make the last metres smooth in the return rather than a cliff;
(c) whether final-checkpoint reliability, not best-checkpoint success, then
improves. Hypothesis only; not tested.

## Q-015 — Under which conditions does the PPO policy overtake NMPC?

Candidate contribution, not yet a finding. The robustness package
(`20261205-0026_comparison_maneuver-robustness`) shows the best PPO policy ahead of this NMPC under large sensor
noise and under a wrong trailer length, level with it at nominal conditions
and under moderate noise behind an observer, and level in time once cruise
speeds match. The literature read at abstract level (Koryakovskiy et al.
2017; Lin et al. 2020; Ghignone et al. 2023) reports the same shape on other
systems: model-based control ahead with an accurate model, learned control
ahead past some level of model error. No published head-to-head for
tractor-semitrailer reverse docking was found in that search, which is not
proof that none exists.

Before this can be claimed:

- Give NMPC the measured trailer rear position, or an online estimate of the
  trailer length, and repeat the mismatch sweep. As run, the PPO observation
  carries the true geometry and NMPC's does not.
- Replace the fixed-gain observer by a tuned EKF or moving-horizon estimator
  and retune NMPC weights under noise on separate episodes.
- Add bias and latency; source the position and heading noise magnitudes.
- Use several PPO seeds selected on validation, not the best seed of a
  campaign, and a fresh episode set that chose nothing.
- Repeat in MuJoCo.
- Robust PPO training (variant U) must work first, or the PPO side of the
  comparison is a single lucky policy; see Q-014.

## Q-016 — What in staged training helped, and independence of seeds with several copies

Staged training on variant T gave two good final policies of three while
direct training with the same settings gave none of three, yet the first
stage ended without a single training success. Candidates: the optimizer,
schedule and normalization restart at each stage; the longer total budget;
exposure to narrow headings. A control that restarts those without changing
the start distribution would separate them. Separately, seeds 0, 1, 2 with
eight copies seeded `seed + i` share most first-episode starts; later studies
should space seeds by the number of copies.

## Q-017 — Maneuver NMPC speed in MuJoCo

The maneuver NMPC plans from its own commanded speed and never re-anchors it
to the measured speed (D-029 addendum 2). In 2D the two agree. In MuJoCo,
where the drive does not follow the command exactly, the planned speed could
run ahead of the real one. Plausible from the code; not observed, not tested.

## Q-018 — Updates to Q-014, Q-015 and Q-016, and why robust training fails

Evidence: `20261205-1135_ppo_maneuver-finetune-stability`.

- **Q-014 (final alignment).** Partly answered, and the hypothesis is
  weakened. A control arm that keeps training the Q policy on its own task
  degrades it at learning rate 3e-4 and not at 3e-5, so the destruction of
  working policies is first of all a training-step-size effect. Failed
  checkpoints are not only rear-wall collisions; some stall. The slow-arrival
  idea itself is still untested: the approach-speed penalty at weight 2.0
  did not make the policies arrive slowly. Open: a stronger penalty or a
  speed condition in the success test; which of step size, optimizer reset
  and value-function mismatch matters.
- **Q-015 (when PPO overtakes NMPC).** The trailer-length item is done in
  its upper-bound form: with the true length NMPC equals PPO at 7-11 m. The
  remaining candidate is measurement noise above L3, with the caveats
  already listed. An online length estimator for NMPC was not built.
- **Q-016 (staged training).** Not addressed. The low learning rate now gives
  usable final policies on variant S without stages (91, 81, 88 on
  validation against 87, 8, 83 for the staged arm), which removes the main
  reason to pursue it.
- **New: variant U.** At 3e-5 all three seeds lose a working policy between
  about 160k and 400k steps and end at 0 of 100 even at nominal conditions,
  with the vehicle about 3 m beside the bay. At 3e-4 the 100k checkpoints
  were still good. Candidates: noise in the observation during the final
  alignment, where 10 cm is half the lateral tolerance; a trailer length
  that the observation does not state; the return falling as a sign that
  the value estimates of the starting policy are wrong for this task. A
  first step is to train on noise alone and on length alone.
- **Still needed for a claim about PPO reliability:** several independent
  starting policies (every run here starts from one), and a fresh test set.

## Q-019 — After the final test

Evidence: `20261205-1837_comparison_maneuver-final-test`.

- The selected PPO policy and NMPC are level (93 and 92 of 100, 5 discordant
  episodes). Open: whether that holds for independently trained starting
  policies; all candidates descend from one.
- Both methods now fail mostly by stalling or jackknifing on the same few
  layouts (layouts 0, 2, 4, 7, 8 and 10 of the second test set account for
  every PPO failure and six of eight NMPC failures). Whether these are route
  problems common to both (the planner's path) rather than controller
  problems has not been examined.
- No matched-speed NMPC run exists on hard layouts.

## Q-020 — Raised by the feature ladder

- **Why does the original yard reward fail completely?** All three B0 seeds
  end every episode in a jackknife. Which reward term is responsible was not
  isolated; B0r changes the whole task file at once.
- **Does PPO benefit from the speed action at all?** The selected
  fixed-speed policy scored 39 on hard layouts against 30 with the speed
  action (discordant 11 / 2), but each is one selected seed and neither saw
  obstacles in training. A fixed-speed policy trained on obstacle and hard
  layouts would answer it.
- **Why does LQR get worse on planned routes in the open yard (55 to 43)?**
  Not investigated.
- **Seed spread.** Validation ranged 63-98 for B2 and 85-100 for B0r at
  identical settings; ladder steps need more seeds before small differences
  are claimed.
