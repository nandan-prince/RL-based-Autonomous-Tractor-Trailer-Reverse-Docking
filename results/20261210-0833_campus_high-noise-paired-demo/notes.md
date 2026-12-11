# Selected high-noise campus replay

The selected illustration uses Door 30 on the 40-door campus, seed 820001,
and the 217.156 m Hybrid A* route from trailer-tail site pose
(20 m, -86 m, 0 degrees yaw, 0 degrees articulation). Parked trailers
participated in collision. Pose measurements used zero-mean Gaussian noise
with 0.40 m standard deviation on each position coordinate and 2 degrees
each on tractor heading and articulation. Both controllers received the
same fixed-gain observer with gain 0.1 and reset from the same seeded
measurement stream. The initial true state and numerical estimate were
checked for equality across both rollouts.

Policy 2 docked at 234.1 simulated seconds. Maneuver NMPC reached the stall
cutoff at 394.8 simulated seconds with the trailer tail 7.49 m from the goal.
It had no collision in this run. At the preceding candidate seed, 820000,
Policy 2 collided and NMPC was skipped under the PPO-first selection rule.
See screening.csv for this selection sequence. The videos illustrate these
observed trajectories and cannot estimate comparative docking reliability.

The replay renders archived MuJoCo qpos at 4x using one shared camera rule
and the current checkerboard scenery. It includes the final simulated state
of each rollout and presents NMPC before PPO.
