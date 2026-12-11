"""Route geometry versus outcomes: args repo metrics.csv routes_cache seed_train seed_heldout episodes."""
import csv, math, os, sys
from collections import defaultdict
from pathlib import Path

REPO, METRICS, CACHE = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
SEEDS = {"train": int(sys.argv[4]), "heldout": int(sys.argv[5])}
N = int(sys.argv[6])
os.chdir(REPO)
from trailer_docking.evaluation.episodes import resolve_episodes
from trailer_docking.evaluation.scenarios import Scenario

rows = list(csv.DictReader(open(METRICS)))
out = defaultdict(dict)
for r in rows:
    out[(r["split"], int(r["seed"]))][r["method"]] = r["success"] == "True"


def stats(path):
    pts, dirs = path.points, path.directions
    seg = [math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(pts, pts[1:])]
    legs, cur = [], 0.0
    for i, s in enumerate(seg):
        cur += s
        if i + 1 == len(seg) or (dirs and dirs[i + 1] != dirs[i]):
            legs.append((dirs[i] if dirs else 0, cur)); cur = 0.0
    kmax = 0.0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        h1, h2 = math.atan2(b.y - a.y, b.x - a.x), math.atan2(c.y - b.y, c.x - b.x)
        d = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
        if d < 1.5:  # skip cusps
            kmax = max(kmax, d / max(1e-6, 0.5 * (math.hypot(b.x - a.x, b.y - a.y) + math.hypot(c.x - b.x, c.y - b.y))))
    return dict(length=sum(seg), cusps=len(legs) - 1, min_leg=min(l for _, l in legs), last_leg=legs[-1][1],
                last_dir=legs[-1][0], kmax=kmax)


for split, seed in SEEDS.items():
    os.environ["TRAILER_DOCKING_ROUTE_CACHE"] = str(Path(CACHE) / split)
    scenario = Scenario.load(REPO / "configs" / "scenarios" / f"yard_maneuver_{split}_l_v1.yaml")
    eps = []
    for start in range(0, N, 5):  # same chunking as the evaluation, so episodes match
        eps += resolve_episodes(scenario, episodes=5, seed=seed + start)
    table = []
    for i, e in enumerate(eps):
        res = out[(split, seed + i)]
        ppo = [v for k, v in res.items() if k not in ("nmpc", "lqr") and not k.endswith("s2")]
        s = stats(e.reference_path)
        s.update(nmpc=res["nmpc"], ppo=sum(ppo), group="both_fail" if not res["nmpc"] and not any(ppo) else
                 "both_ok" if res["nmpc"] and all(ppo) else "mixed")
        table.append(s)
    print(f"== {split}: {len(table)} episodes")
    for g in ("both_ok", "mixed", "both_fail"):
        sel = [t for t in table if t["group"] == g]
        if not sel:
            continue
        mean = lambda k: sum(t[k] for t in sel) / len(sel)
        print(f"  {g:9s} n={len(sel):3d} length={mean('length'):5.1f} cusps={mean('cusps'):.2f} min_leg={mean('min_leg'):5.1f} "
              f"last_leg={mean('last_leg'):5.1f} kmax={mean('kmax'):.3f} short_leg(<3m)={sum(t['min_leg'] < 3 for t in sel)} "
              f"last_leg<8m={sum(t['last_leg'] < 8 for t in sel)} cusps>=2: {sum(t['cusps'] >= 2 for t in sel)}")
