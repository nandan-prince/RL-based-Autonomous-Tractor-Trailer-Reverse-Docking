"""Headless reward-variant PPO runs at below-normal priority."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo, out, steps, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
variants, seeds = sys.argv[5].split(","), [int(s) for s in sys.argv[6].split(",")]
extra = sys.argv[7:]
python = repo / ".venv" / "Scripts" / "python.exe"
out.mkdir(parents=True, exist_ok=True)

def run(job):
    variant, seed = job
    name = f"{tag}-{variant}-s{seed}"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TRAILER_DOCKING_ROUTE_CACHE=str(out / "routes" / name))
    command = [str(python), "-m", "trailer_docking.training.cli", "train",
               "--scenario", f"configs/scenarios/yard_maneuver_train_{variant}_v1.yaml",
               "--timesteps", steps, "--max-episode-steps", "1500", "--purpose", name,
               "--seed", str(seed), "--eval-episodes", "50", "--output-root", str(out), *extra]
    started = time.time()
    with open(out / f"{name}.log", "w") as log:
        code = subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                              creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW).returncode
    print(f"{name}: exit {code} after {time.time() - started:.0f} s", flush=True)

with ThreadPoolExecutor(8) as pool:
    list(pool.map(run, [(v, s) for s in seeds for v in variants]))
print("all done", flush=True)
