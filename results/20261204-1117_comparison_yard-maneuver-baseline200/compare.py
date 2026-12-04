"""Paired evaluation: PPO bundles, NMPC and LQR on the same frozen episodes."""
import csv, json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EPISODES = int(sys.argv[3]); ROOTS = sys.argv[4:]          # study output roots holding PPO campaigns
SEEDS = {"train": int(os.environ.get("SEED_TRAIN", 300_000)), "heldout": int(os.environ.get("SEED_HELDOUT", 200_000))}
CHUNK = 5; BIN = 50_000


def run(job):
    kind, name, source, variant, split, start, count = job
    os.environ["OMP_NUM_THREADS"] = "1"; import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    os.environ["TRAILER_DOCKING_ROUTE_CACHE"] = str(OUT / "routes" / split)
    os.chdir(REPO)
    import torch; torch.set_num_threads(1)
    from trailer_docking.evaluation.episodes import resolve_episodes
    from trailer_docking.evaluation.scenarios import Scenario
    from trailer_docking.training.evaluate import run_docking_test
    scenario = Scenario.load(REPO / "configs" / "scenarios" / f"yard_maneuver_{split}_{variant}_v1.yaml")
    episodes = resolve_episodes(scenario, episodes=count, seed=SEEDS[split] + start)
    options = dict(episodes=count, max_episode_steps=None, resolved_episodes=episodes)
    if kind == "ppo":
        from trailer_docking.training.bundle import load_bundle
        results = run_docking_test(scenario, load_bundle(source).load_policy(), **options)
    else:
        from trailer_docking.training import methods
        factory = methods.nmpc_controller_factory() if kind == "nmpc" else methods.lqr_controller_factory()
        results = run_docking_test(scenario, None, controller_factory=factory, **options)
    rows = [dict(method=name, split=split, seed=r.episode_seed, layout=e.obstacle_layout, outcome=r.outcome, success=r.success,
                 steps=r.steps, lateral=r.final_lateral_error, longitudinal=r.final_longitudinal_error, yaw=r.final_yaw_error,
                 max_articulation=r.max_abs_articulation, time=r.maneuver_time, path_length=r.path_length,
                 steering_rate_rms=r.steering_rate_rms, solve_failures=r.solve_failures, policy_ms=r.mean_policy_time_ms,
                 route_points=len(e.reference_path.points), route_directed=bool(e.reference_path.directions),
                 episode_fingerprint=r.episode_fingerprint) for r, e in zip(results, episodes)]
    return rows


def curve(metrics):
    rows = list(csv.DictReader(open(metrics)))
    bins = {}
    for row in rows:
        bins.setdefault(int(row["timesteps"]) // BIN, []).append(row)
    return [{"timesteps": (k + 1) * BIN, "episodes": len(v),
             "success_rate": sum(r["success"] == "True" for r in v) / len(v),
             "mean_return": sum(float(r["total_reward"]) for r in v) / len(v),
             "outcomes": dict(Counter(r["outcome"] for r in v))} for k, v in sorted(bins.items())]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, curves = [], {}
    chunks = [(s, min(CHUNK, EPISODES - s)) for s in range(0, EPISODES, CHUNK)]
    for split in SEEDS:
        for kind in ("nmpc", "lqr"):
            # Reward terms do not affect a classical controller or the frozen episode.
            jobs += [(kind, kind, None, os.environ.get("CLASSICAL_VARIANT", "e"), split, s, c) for s, c in chunks]
    for root in ROOTS:
        for campaign in sorted((Path(root) / "artifacts").glob("*-campaign")):
            label = campaign.name.split("_ppo_")[1].removesuffix("-campaign")
            variant = label.split("-")[-2]
            bundle = campaign / "policy_bundle.dockpolicy.zip"
            metrics = Path(root) / "results" / campaign.name.replace("-campaign", "-run-1-of-1") / "metrics.csv"
            if metrics.is_file():
                curves[label] = curve(metrics)
            if bundle.is_file():
                for split in SEEDS:
                    jobs += [("ppo", label, str(bundle), variant, split, s, c) for s, c in chunks]
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("POOL", "12"))) as pool:
        for part in pool.map(run, jobs):
            rows += part
            print(part[0]["method"], part[0]["split"], [r["outcome"][:4] for r in part], flush=True)
    with open(OUT / "episodes.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for row in rows:
        summary.setdefault(row["method"], {}).setdefault(row["split"], []).append(row)
    table = {m: {s: {"episodes": len(v), "success_rate": sum(r["success"] for r in v) / len(v),
                     "outcomes": dict(Counter(r["outcome"] for r in v)),
                     "mean_max_articulation": sum(r["max_articulation"] for r in v) / len(v),
                     "mean_abs_lateral_success": (lambda ok: sum(abs(r["lateral"]) for r in ok) / len(ok) if ok else None)([r for r in v if r["success"]]),
                     "mean_policy_ms": sum(r["policy_ms"] for r in v) / len(v)} for s, v in d.items()} for m, d in summary.items()}
    (OUT / "summary.json").write_text(json.dumps({"episodes_per_split": EPISODES, "seeds": SEEDS, "methods": table, "learning_curves": curves}, indent=1))
    for m, d in sorted(table.items()):
        print(m, {s: (round(v["success_rate"], 2), v["outcomes"]) for s, v in d.items()})
