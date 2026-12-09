"""Deterministic evaluation of PPO checkpoints on the frozen paired episodes of compare.py."""
import csv, json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
REPO, OUT, EPISODES, VARIANT = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
POLICIES = dict(item.split("=", 1) for item in sys.argv[5:])
SEEDS = {"train": int(os.environ.get("SEED_TRAIN", 300_000)), "heldout": int(os.environ.get("SEED_HELDOUT", 200_000))}; CHUNK = 10

def run(job):
    name, source, split, start, count = job
    os.environ["OMP_NUM_THREADS"] = "1"; import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000); os.environ["TRAILER_DOCKING_ROUTE_CACHE"] = str(OUT / "routes" / split)
    os.chdir(REPO)
    import torch; torch.set_num_threads(1)
    from trailer_docking.evaluation.episodes import resolve_episodes
    from trailer_docking.evaluation.scenarios import Scenario
    from trailer_docking.training.evaluate import run_docking_test, load_policy
    scenario = Scenario.load(REPO / "configs" / "scenarios" / f"yard_maneuver_{split}_{VARIANT}_v1.yaml")
    episodes = resolve_episodes(scenario, episodes=count, seed=SEEDS[split] + start)
    results = run_docking_test(scenario, load_policy(source), episodes=count, max_episode_steps=None, resolved_episodes=episodes)
    return [dict(method=name, split=split, seed=r.episode_seed, layout=e.obstacle_layout, outcome=r.outcome, success=r.success,
                 steps=r.steps, lateral=r.final_lateral_error, longitudinal=r.final_longitudinal_error, yaw=r.final_yaw_error,
                 max_articulation=r.max_abs_articulation, time=r.maneuver_time, path_length=r.path_length,
                 steering_rate_rms=r.steering_rate_rms, policy_ms=r.mean_policy_time_ms,
                 episode_fingerprint=r.episode_fingerprint) for r, e in zip(results, episodes)]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, p, split, s, min(CHUNK, EPISODES - s)) for n, p in POLICIES.items() for split in SEEDS for s in range(0, EPISODES, CHUNK)]
    with ProcessPoolExecutor(int(os.environ.get("POOL", "5"))) as pool:
        rows = [row for part in pool.map(run, jobs) for row in part]
    with open(OUT / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {}
    for n in POLICIES:
        for split in SEEDS:
            sel = [r for r in rows if r["method"] == n and r["split"] == split]
            ok = [r for r in sel if r["success"]]
            summary.setdefault(n, {})[split] = dict(episodes=len(sel), success_rate=len(ok) / len(sel), outcomes=dict(Counter(r["outcome"] for r in sel)),
                mean_abs_lateral_success=(sum(abs(r["lateral"]) for r in ok) / len(ok)) if ok else None,
                mean_max_articulation=sum(r["max_articulation"] for r in sel) / len(sel), mean_time_success=(sum(r["time"] for r in ok) / len(ok)) if ok else None)
            print(n, split, summary[n][split], flush=True)
    json.dump(dict(episodes_per_split=EPISODES, seeds=SEEDS, variant=VARIANT, policies=POLICIES, methods=summary), open(OUT / "summary.json", "w"), indent=1)
