# LTL service-center demonstrator

## Multi-rig MuJoCo campus

The [2D Gymnasium setup](../../src/trailer_docking/environments/README.md#set-up-the-40-door-campus-for-ppo)
uses the same 40-door map as the fleet. Install the MuJoCo and controller
extras to run the fleet demonstration.

```bash
.venv/bin/python -m pip install -e '.[mujoco,control]'
.venv/bin/python scripts/run_campus_fleet.py --headless
```

On macOS, open the live MuJoCo viewer with the bundled launcher.

```bash
.venv/bin/python .venv/bin/mjpython scripts/run_campus_fleet.py
```

On Linux, use `.venv/bin/python scripts/run_campus_fleet.py` for the live view.
The default demonstration assigns one rig each to Doors 10 and 30. Door
assignments must be distinct and free. To choose starts, repeat
`--rig DOOR TAIL_X TAIL_Y YAW_DEG HITCH_DEG` once per rig. Coordinates use
the fixed campus site frame. This example docks three rigs from aligned
starts, with two on the same face.

```bash
.venv/bin/python scripts/run_campus_fleet.py --headless \
  --rig 6 33 -19.215 0 0 --rig 10 33 -2.135 0 0 --rig 30 -63 2.135 180 0
```

The CLI runs an LQR controller per rig. The
`CampusFleet` Python API also accepts external actions with `step`, keyed by
door, and exposes per-rig `controller_context` values.

Each rig has a separate planned route and actuator set within one MuJoCo
model. Controllers advance together, completed rigs receive a zero-speed
command, and a physical collision ends the fleet run. Routes are planned
independently against static geometry. Moving rigs can block each other or
collide when their routes overlap in time.

## Forty-door campus

The live viewer's service-center preset is a 320 m by 200 m campus, four times
the drivable footprint of the original 160 m by 100 m yard. The cross-dock has
20 equally spaced doors on each face, with 21 occupied doors and 58 trailers
parked in staging rows. Entries 01–20 face positive site X. Entries 21–40
face negative site X. The east facade lies on site X = 0, the west facade on
site X = −30 m, and site Y runs along the building. The scenery uses the
supplied reference's central warehouse, opposing aprons, and staging rows.
One asphalt surface spans the full campus, with painted lane and staging
markings. MuJoCo uses a single flat ground plane for wheel contact across the
campus, and the yard's fences, structures, and parked trailers bound the
drivable area.

```bash
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --service-center
```

The **Service Center Route Setup** window opens on startup. Press **period**
(`.`) to reopen it, or click **Choose door and start pose** in the Sensor
Noise panel. Select a free door and enter the trailer-tail site X and Y,
trailer yaw, and hitch angle. Click **Plan route** and then press **Enter**
in the viewer to drive. Use the manual placement keys and **P** to plan from
the edited pose. Use **F9** to change cameras and **F10** to show or hide the
route. These function keys may require **Fn** on macOS.

```bash
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --service-center \
  --dock-door 10 --start-tail 42 -105 -90 0
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --service-center \
  --dock-door 30 --start-tail -72 105 90 0
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --service-center \
  --dock-door 30 --start-tail 20 -86 0 0
```

Press **P** to plan. The first two commands produced 143.1 m routes to opposite
faces. Policy 2 docked in 148.6 simulated seconds and B4 in 149.0 seconds on
both exact-state runs. The third command starts on the east side and goes
around the terminal to Door 30 on the west side. Its 217.2 m route had two
direction changes. Policy 2 docked in 233.1 simulated seconds and B4 in
235.5 seconds. These are seeded demonstration runs. Other placements can
produce different outcomes.

The paired high-noise recording tool screens the configured seeds for a
successful Policy 2 replay and then runs maneuver NMPC on the same frozen
route, start, seed, and filtered noise. It renders the selected traces as two
MP4s and one consecutive NMPC-then-PPO video. Use the screen and record stages
with a fresh experiment ID to generate a new pair.

Door selection re-expresses the start, obstacles, and reference in the new
dock-local frame. The rendering stays in one fixed coordinate frame to keep
the building stable while the target changes. The 3.70 m by 18 m scoring
envelope and controller inputs remain the same. The campus task allows up to
900 simulated seconds per episode and reuses the existing stall detector.
If the initial Hybrid A* search exhausts its budget, the viewer retries the
campus with a higher heuristic weight and can also try the standard start
connector. It reports failure when none of these searches succeeds.

The original 12-door scene is available with **`--small-yard`**. The existing
**`--demo`** command still runs the original recorded Door 06 scenario.

## Original twelve-door terminal

The presentation scene extends the existing full-size maneuver task with a
separately configured MuJoCo terminal. It uses the active loading door's local
frame. The façade is near `x = 0`, the apron is in `+x`, the doors are
spaced along `y`, and `+z` is up. Each selected door moves the other facility
features into that door's local frame. The active rig retains the full-size
vehicle specification, including its 14.0 by 2.55 m semitrailer. The original
3.70 by 18.0 m target envelope still scores docking. The 2.74 m door opening
and 1.25 m platform are visual dimensions.

The [layout YAML](../../configs/environments/ltl_service_center_v1.yaml) defines
a 160 m wide, 100 m deep operating yard and a 65 by 18 by 6 m terminal. The rear
fence encloses the building behind the dock line. Seven of the twelve doors
are occupied and two additional trailers are staged outside the apron. Doors
05, 06, 07, 09, and 11 are selectable. The default assigned door is 06.

The render model contains the facade, painted approach markings, fence rails,
gatehouse, lighting, and static trailer details. The physical model and
Hybrid A* share the same rectangular footprints for the perimeter, structural
obstacles, and parked trailers. The fence opening is 11 m wide. The exterior
road and gate are presentation geometry around the docking task, whose
workspace still ends at the configured yard bounds. Only the assigned door
uses the original scored bay and dock walls. Per-door entries in the
[occupancy manifest](../../reports/presentation/figures/ltl_service_center/occupancy.json)
include the approach line, goal pose, opening, scoring envelope and tolerances.
`--visual-only-trailers` keeps the scenery and removes the parked trailers
from physics and planning. It is for compatibility and visualization.

The building and apron are an illustrative design. XPO's Salt Lake City and
the FedEx Freight Pontiac terminal provided visual references. Serco's
planning article informed the space reserved for maneuvering. The supplied
MHI and McGuire PDFs could not be verified, so the bay spacing, opening, and
platform dimensions are treated as build-brief inputs. The project contains
no company logos or external visual assets.

- [XPO Salt Lake City service center](https://news.xpo.com/2937/xpo-completes-expansion-of-salt-lake-city-service-center-to-add-capacity/)
- [Setzer Properties cross-dock terminal](https://setzerproperties.com/project/fedex-freight-2/)
- [Serco loading-dock planning](https://www.sercodockproducts.com/blog/careful-early-planning-is-key-to-designing-loading-docks-that-are-both-highly-efficient-and-safe)

## Launch and reproduce

From the repository root on macOS:

```bash
.venv/bin/python .venv/bin/mjpython scripts/view_quarter_arc_live.py --demo --camera dock_approach
```

The viewer plans from the configuration's fixed start and then pauses. Press
`Enter` to run Policy 2. Press `F9` to cycle the overview, approach, overhead,
door-side, and moving follow views, and `F10` to hide or show the route. On
keyboards with system media keys, use `Fn-F9` and `Fn-F10`. Use `--service-center`
for manual placement or `--dock-door 07` to assign an alternate free door.
The existing viewer invocation opens the legacy scene. Camera and pose
controls, sensor noise, and all four controller selectors remain available.

Generate matched aerial and approach stills, the occupancy manifest, and a
4x replay using:

```bash
.venv/bin/python .venv/bin/mjpython scripts/export_service_center_demo.py --record
```

Pass `--hide-route` to either command for clean visuals. The automated
recording uses Policy 2 in physical-trailer mode under exact state. This
single replay is a functional demo. The benchmark controller results retain
their original scenario definitions.
