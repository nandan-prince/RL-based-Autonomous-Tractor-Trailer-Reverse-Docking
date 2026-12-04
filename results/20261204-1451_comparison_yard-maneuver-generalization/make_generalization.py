"""Write zero-shot generalization scenarios for task variants L and P."""
import math
import random
from dataclasses import replace
from pathlib import Path

import yaml

from trailer_docking.evaluation.episodes import resolve_episodes
from trailer_docking.evaluation.scenarios import Scenario, StartDistribution

SCEN = Path("configs/scenarios")
held = Scenario.load(SCEN / "yard_maneuver_heldout_l_v1.yaml")
train_n = Scenario.load(SCEN / "yard_maneuver_train_n_v1.yaml")
Obstacle = type(held.obstacle_layouts[0][0])
rng = random.Random(77_001)
SIZES = [(1.5, 1.5, 2.0), (2.4, 1.2, 2.0), (6.0, 2.5, 3.0), (3.0, 2.0, 2.5), (4.0, 1.5, 2.0)]


def candidate():
    boxes = []
    for side in (1.0, -1.0):
        if rng.random() < 0.45:
            boxes.append(dict(x=7.75, y=side * rng.choice([10.0, 13.5, 17.0]), length=14.0, width=2.6, yaw=0.0, height=4.0))
    for _ in range(rng.randint(1, 4)):
        length, width, height = rng.choice(SIZES)
        boxes.append(dict(x=round(rng.uniform(18.0, 32.0), 1), y=round(rng.choice([1, -1]) * rng.uniform(6.5, 11.0), 1),
                          length=length, width=width, yaw=round(rng.uniform(-0.6, 0.6), 2), height=height))
    for i, a in enumerate(boxes):
        for b in boxes[:i]:
            if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.5 * (a["length"] + b["length"]) + 1.0:
                return None
    return tuple(Obstacle(**box) for box in boxes)


layouts = []
while len(layouts) < 12:
    layout = candidate()
    if layout is None or layout in layouts or layout in held.obstacle_layouts or layout in train_n.obstacle_layouts:
        continue
    trial = replace(held, name="trial", obstacle_layouts=(layout,))
    try:
        trial.build()
        episodes = resolve_episodes(trial, episodes=6, seed=950_000 + len(layouts) * 10)
    except Exception as error:
        print("rejected:", str(error)[:70])
        continue
    if not all(e.reference_path.directions for e in episodes):
        continue
    layouts.append(layout)

CASES = {
    "newlayouts": (dict(obstacle_layouts=tuple(layouts)), "twelve generated obstacle layouts not used for training or tuning"),
    "shorttrailer": (dict(overrides=replace(held.overrides, trailer_hitch_to_axle=7.5)), "trailer hitch-to-axle 7.5 m instead of 9.0 m"),
    "longtrailer": (dict(overrides=replace(held.overrides, trailer_hitch_to_axle=10.5)), "trailer hitch-to-axle 10.5 m instead of 9.0 m"),
    "narrowbay": (dict(overrides=replace(held.overrides, dock_interior_width=3.3)), "bay interior width 3.3 m instead of 3.7 m"),
    "widestart": (dict(start=StartDistribution((10.0, 32.0), (-9.0, 9.0), (-0.45, 0.45), (-0.08, 0.08))),
                  "wider start distribution: standoff 10-32 m, lateral +/-9 m, trailer yaw +/-0.45 rad"),
}
for case, (changes, text) in CASES.items():
    for variant in ("l", "p"):
        scenario = replace(held, name=f"yard-maneuver-gen-{case}-{variant}-v1",
                           task_path=held.task_path.replace("_l_v1", f"_{variant}_v1") if isinstance(held.task_path, str)
                           else type(held.task_path)(str(held.task_path).replace("_l_v1", f"_{variant}_v1")), **changes)
        try:
            scenario.build()
        except Exception as error:
            print("REFUSED", case, variant, error)
            continue
        header = (f"# Zero-shot generalization test, task variant {variant.upper()}: held-out obstacle layouts with\n"
                  f"# {text}. Evaluation only; never train on this file.\n")
        (SCEN / f"yard_maneuver_gen_{case}_{variant}_v1.yaml").write_text(
            header + yaml.safe_dump(scenario.to_dict(), sort_keys=False), encoding="utf-8")
        Scenario.load(SCEN / f"yard_maneuver_gen_{case}_{variant}_v1.yaml").build()
        print("wrote", case, variant)
