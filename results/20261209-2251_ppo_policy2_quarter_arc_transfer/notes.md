# Policy 2 original-side 90° replay

This paired deterministic replay used the full-size variant-Q/B3 checkpoint
from the presentation and the existing positive-side quarter-arc fixture.
The reference has a 12 m radius and a tangent straight toward the bay.
The test used a 90° aligned tractor–trailer start, no obstacles or
measurement noise, and the same frozen episode and policy weights in
Gymnasium and MuJoCo. The 3D recorder drew a separate visual copy of the
truck with the redesigned cab. The dynamics advanced on the original
MuJoCo model.

| Simulator | Outcome | Time (s) | Trailer-tail distance to target (m) | Forward travel (m) |
| --- | --- | ---: | ---: | ---: |
| Gymnasium | Docked | 55.4 | 0.213 | 0 |
| MuJoCo | Docked | 58.4 | 0.183 | 0 |

This fixture transposes the original-side 90° approach to the full-size
rig. The earlier variant-Q video started at 90° on a Hybrid A* obstacle
detour. The earlier fixed quarter-arc probe evaluated the later B4
checkpoint. This experiment covers one paired start. It does not estimate
a success rate across starting poses or obstacle layouts.

The MP4s and GIFs are in
`reports/presentation/media/policy2_quarter_arc/`. The raw tracking CSVs
and rendered MJCF are in `artifacts/20261209-2251_ppo_policy2_quarter_arc_transfer/`.
