# 30-degree approach reward ablation

This exploratory 2×2 comparison crosses a heading gate on positive path
progress with near-dock pose shaping. All four arms share the same weights-only
initialization, optimizer configuration, training seed, and physical scenarios.
The action space, nominal reverse speed, and termination rules are shared.
Twenty validation starts use the same physical poses and routes across all arms.

The gate preserves positive progress credit through 10° of local path-heading
error, tapers credit to zero at 20°, and preserves negative progress and
lateral correction. Near-dock shaping pays the stepwise change in a product
of three linear factors, scaled by 40. The factors reach zero at 1 m rear-point
distance, 15° dock heading error, and 20° articulation. Success or a failure
event clears the score. A safe timeout retains the final score. A departure
from the scoring region reverses previously earned shaping in undiscounted
return. Discounted PPO returns can still weight entry and exit differently.

All training arms recorded zero docks. The validation replays produced zero
docks, zero straight-leg recoveries, and zero aligned approaches inside 1 m
across all checked checkpoints. The final heading-only policy never sampled
the straight approach on validation. The final combined policy only sampled
it on seven starts, so its error covers fewer starts than the baseline's
20-start mean. The final near-dock-only policy exited the workspace 15 times,
jackknifed three times, and timed out twice. Training logs record total
episode reward and outcome. They do not show how often the near-dock term
paid during stochastic training.

The manifest records each command and links the run manifests, which contain
output paths, package versions, and policy checksums. Input YAML snapshots
are under inputs/configs/. Apply inputs/code.patch from the recorded base
commit and restore the YAML snapshots to their declared paths. Set the
warm-start path to a local copy matching its recorded checksum. Policy
weights are stored in ignored artifact directories.

The four replay CSVs contain per-start metrics, including checkpoint hashes.
The metrics CSV and JSON summary aggregate each arm and checkpoint separately.
Each straight-approach mean uses episodes with samples in that region and
records the number of contributing episodes. Closest aligned distance is blank
if no pose meets the heading and articulation limits.
