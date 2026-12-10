# Policy 2 wall-contact diagnostic

Seed 820000 and the level-5 noise settings match the archived slide pair.
The shared task validator checks the full trailer footprint against the
usable painted bay and scores rear-wall overlap in both backends.
The MuJoCo scene additionally has physical side walls.

The baseline 2D replay docked at 40.9 s. The baseline MuJoCo replay
terminated at 52.0 s with the shared classifier reporting
`trailer:rear_wall`. The trailer footprint reached 0.138 m in dock-local
x, inside the 0.15 m rear-wall safety margin. The MuJoCo solver also
reported left-wall contacts during the rollout. In the diagnostic with
both MuJoCo side-wall contact masks disabled, Policy 2 still crossed
the rear-wall safety margin at 44.2 s. The rear-wall collision checks
and all obstacle checks were active in both MuJoCo runs. Physical
side-wall contact therefore influenced the rollout but was unnecessary
for the terminal failure on this seed.
