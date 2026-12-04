"""Write yard maneuver variants N (20 training layouts) and P (no ranges, no clearance term)."""
import math
import random
import re
from dataclasses import replace
from pathlib import Path

import yaml

from trailer_docking.evaluation.episodes import resolve_episodes
from trailer_docking.evaluation.scenarios import Scenario

SCEN = Path("configs/scenarios")
ENV = Path("configs/environments")

# ---- variant P: variant L without range readings and without the clearance penalty
text = (ENV / "service_center_maneuver_l_v1.yaml").read_text(encoding="utf-8")
text = text.replace("service-center-maneuver-l-v1", "service-center-maneuver-p-v1")
text = text.replace(
    "# sets steering rate and forward/reverse speed. Variant L:",
    "# sets steering rate and forward/reverse speed. Variant P: variant L without\n"
    "# range readings and without the clearance penalty (obstacle-sensing ablation).\n"
    "# Variant L:",
)
text, n1 = re.subn(r"clearance_rays: 8", "clearance_rays: 0", text)
text, n2 = re.subn(r"\n  clearance: 1\.0\n", "\n  clearance: 0.0\n", text)
assert n1 == 1 and n2 == 1
(ENV / "service_center_maneuver_p_v1.yaml").write_text(text, encoding="utf-8")
for split in ("train", "heldout"):
    t = (SCEN / f"yard_maneuver_{split}_l_v1.yaml").read_text(encoding="utf-8")
    t = t.replace(f"yard-maneuver-{split}-l-v1", f"yard-maneuver-{split}-p-v1")
    t = t.replace("service_center_maneuver_l_v1.yaml", "service_center_maneuver_p_v1.yaml")
    t = t.replace("reward variant I.", "variant P (L without range readings or clearance penalty).")
    (SCEN / f"yard_maneuver_{split}_p_v1.yaml").write_text(t, encoding="utf-8")
    Scenario.load(SCEN / f"yard_maneuver_{split}_p_v1.yaml").build()

# ---- variant N: the five L training layouts plus fifteen generated ones
base = Scenario.load(SCEN / "yard_maneuver_train_l_v1.yaml")
held = Scenario.load(SCEN / "yard_maneuver_heldout_l_v1.yaml")
Obstacle = type(base.obstacle_layouts[1][0])
rng = random.Random(20261204)
SIZES = [(1.5, 1.5, 2.0), (2.4, 1.2, 2.0), (6.0, 2.5, 3.0), (3.0, 2.0, 2.5)]


def candidate():
    boxes = []
    for side in (1.0, -1.0):
        if rng.random() < 0.45:
            boxes.append(dict(x=7.75, y=side * rng.choice([10.0, 13.5]), length=14.0, width=2.6, yaw=0.0, height=4.0))
    for _ in range(rng.randint(1, 3)):
        length, width, height = rng.choice(SIZES)
        boxes.append(dict(x=round(rng.uniform(19.0, 30.0), 1), y=round(rng.choice([1, -1]) * rng.uniform(6.5, 10.0), 1),
                          length=length, width=width, yaw=round(rng.uniform(-0.5, 0.5), 2), height=height))
    for i, a in enumerate(boxes):
        for b in boxes[:i]:
            if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.5 * (a["length"] + b["length"]) + 1.0:
                return None
    return tuple(Obstacle(**box) for box in boxes)


layouts = list(base.obstacle_layouts)
while len(layouts) < 20:
    layout = candidate()
    if layout is None or layout in layouts or layout in held.obstacle_layouts:
        continue
    trial = replace(base, name="trial", obstacle_layouts=(layout,))
    try:
        trial.build()
        episodes = resolve_episodes(trial, episodes=6, seed=900_000 + len(layouts) * 10)
    except Exception as error:  # refused layout: try another
        print("rejected:", str(error)[:80])
        continue
    if not all(e.reference_path.directions for e in episodes):
        print("rejected: planner fallback")
        continue
    layouts.append(layout)
    print("accepted", len(layouts))
scenario = replace(base, name="yard-maneuver-train-n-v1", obstacle_layouts=tuple(layouts))
scenario.build()
header = ("# Variant N: task and reward of variant L with twenty training obstacle layouts\n"
          "# (the five of variant L plus fifteen generated with a fixed seed; none equals a\n"
          "# held-out layout). Evaluate on the variant-L training and held-out scenarios.\n")
(SCEN / "yard_maneuver_train_n_v1.yaml").write_text(header + yaml.safe_dump(scenario.to_dict(), sort_keys=False), encoding="utf-8")
print(len(Scenario.load(SCEN / "yard_maneuver_train_n_v1.yaml").obstacle_layouts), "layouts")
