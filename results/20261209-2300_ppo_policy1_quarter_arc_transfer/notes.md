# Policy 1 original-side 90° replay

The fixed-reverse B0r policy replayed the same physical start, vehicle,
12 m-radius quarter arc, tangent straight, dock and terminal criteria
as the Policy 2 test. The checkpoint was unchanged. The test uses the
fixed-reverse action interface (steering rate and the nominal reverse
target of 0.50 m/s). The direction-capable Policy 2 interface accepts a
second action for target speed. That interface difference is recorded in
the scenario and episode fingerprints, which differ between policies.

| Simulator | Outcome | Time (s) | Trailer-tail distance to target (m) |
| --- | --- | ---: | ---: |
| Gymnasium | Docked | 110.4 | 0.243 |
| MuJoCo | Docked | 114.5 | 0.232 |

Both replays recorded zero forward travel. Policy 2 docked in 55.4 s in
Gymnasium and 58.4 s in MuJoCo on this start. The comparison describes one
matched probe of two selected policies. Both policies had different
training reference sources and exposure to obstacles.

The MP4s and GIFs are in `reports/presentation/media/policy1_quarter_arc/`.
Full tracking CSVs and the render MJCF are in
`artifacts/20261209-2300_ppo_policy1_quarter_arc_transfer/`.
