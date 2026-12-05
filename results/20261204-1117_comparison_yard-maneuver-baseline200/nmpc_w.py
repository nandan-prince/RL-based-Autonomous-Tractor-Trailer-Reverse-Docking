import sys, time, collections
from trailer_docking.controllers import nmpc
nmpc.MANEUVER_SPEED_WEIGHT = float(sys.argv[4])
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.evaluate import run_docking_test
from trailer_docking.training.methods import nmpc_controller_factory
scenario = Scenario.load(sys.argv[1]); n = int(sys.argv[2]); seed = int(sys.argv[3])
t = time.time()
results = run_docking_test(scenario, None, controller_factory=nmpc_controller_factory(), episodes=n, seed=seed, max_episode_steps=None)
for r in results:
    print(r.episode_seed, r.outcome, r.steps, f"lat {r.final_lateral_error:+.2f} long {r.final_longitudinal_error:+.2f} maxart {r.max_abs_articulation:.2f} fails {r.solve_failures} {r.mean_policy_time_ms:.0f} ms", flush=True)
print("weight", sys.argv[4], dict(collections.Counter(r.outcome for r in results)), f"{time.time()-t:.0f}s")
