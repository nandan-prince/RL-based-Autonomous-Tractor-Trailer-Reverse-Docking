"""Paired evaluation over named scenario files.

args: repo out episodes seed cases(comma: e.g. train,heldout,gen_newlayouts) method...
method: nmpc | lqr | name=variant=policy.zip   (variant: task letter the policy was trained on)
Scenario file: configs/scenarios/yard_maneuver_{case}_{variant}_v1.yaml; classical methods use variant l.
Env NMPC_SPEED_WEIGHT overrides the manoeuvre NMPC speed weight.
"""
import csv, json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO, OUT, EPISODES, SEED = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CASES, METHODS = sys.argv[5].split(","), sys.argv[6:]
CHUNK = 10


def run(job):
    case, method, start, count = job
    os.environ["OMP_NUM_THREADS"] = "1"
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    os.environ["TRAILER_DOCKING_ROUTE_CACHE"] = str(OUT / "routes" / case)
    os.chdir(REPO)
    import torch; torch.set_num_threads(1)
    from trailer_docking.evaluation.episodes import resolve_episodes
    from trailer_docking.evaluation.scenarios import Scenario
    from trailer_docking.training.evaluate import load_policy, run_docking_test
    if "=" in method:
        name, variant, source = method.split("=", 2)
    else:
        name, variant, source = method, "l", None
    scenario = Scenario.load(REPO / "configs" / "scenarios" / f"yard_maneuver_{case}_{variant}_v1.yaml")
    episodes = resolve_episodes(scenario, episodes=count, seed=SEED + start)
    options = dict(episodes=count, max_episode_steps=None, resolved_episodes=episodes)
    if source:
        results = run_docking_test(scenario, load_policy(source), **options)
    else:
        from trailer_docking.controllers import nmpc
        from trailer_docking.training import methods
        if os.environ.get("NMPC_SPEED_WEIGHT"):
            nmpc.MANEUVER_SPEED_WEIGHT = float(os.environ["NMPC_SPEED_WEIGHT"])
        factory = methods.nmpc_controller_factory() if name == "nmpc" else methods.lqr_controller_factory()
        results = run_docking_test(scenario, None, controller_factory=factory, **options)
    return [dict(case=case, method=name, seed=r.episode_seed, layout=e.obstacle_layout, outcome=r.outcome, success=r.success,
                 steps=r.steps, lateral=r.final_lateral_error, longitudinal=r.final_longitudinal_error, yaw=r.final_yaw_error,
                 max_articulation=r.max_abs_articulation, time=r.maneuver_time, path_length=r.path_length,
                 steering_rate_rms=r.steering_rate_rms, solve_failures=r.solve_failures, policy_ms=r.mean_policy_time_ms,
                 episode_fingerprint=r.episode_fingerprint) for r, e in zip(results, episodes)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, m, s, min(CHUNK, EPISODES - s)) for m in METHODS for c in CASES for s in range(0, EPISODES, CHUNK)]
    jobs.sort(key=lambda j: "=" in j[1])  # slow classical jobs first
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("POOL", "4"))) as pool:
        for part in pool.map(run, jobs):
            rows += part
    target = OUT / "episodes.csv"
    fresh = not target.exists()
    with open(target, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if fresh:
            writer.writeheader()
        writer.writerows(rows)
    rows = list(csv.DictReader(open(target)))
    table = {}
    for r in rows:
        table.setdefault(r["method"], {}).setdefault(r["case"], []).append(r)
    summary = {m: {c: dict(episodes=len(v), successes=sum(r["success"] == "True" for r in v),
                           outcomes=dict(Counter(r["outcome"] for r in v))) for c, v in d.items()} for m, d in table.items()}
    (OUT / "summary.json").write_text(json.dumps(dict(seed=SEED, methods=summary), indent=1))
    for m, d in summary.items():
        print(m, " | ".join(f"{c} {v['successes']}/{v['episodes']} {v['outcomes']}" for c, v in d.items()), flush=True)
