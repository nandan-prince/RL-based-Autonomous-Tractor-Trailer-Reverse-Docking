"""Run gated curricula (one process per seed) at below-normal priority."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
repo, out, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
seeds, stage1 = [int(s) for s in sys.argv[4].split(",")], sys.argv[5]
python = repo / ".venv" / "Scripts" / "python.exe"; out.mkdir(parents=True, exist_ok=True)
maker = Path(__file__).with_name("make_curriculum.py")
def run(seed):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TRAILER_DOCKING_ROUTE_CACHE=str(out / f"routes-{seed}"))
    cfg = out / f"cfg-{variant}-s{seed}.yaml"
    subprocess.run([str(python), str(maker), variant, str(seed), str(cfg), stage1], cwd=repo, env=env, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    started = time.time()
    with open(out / f"curr-{variant}-s{seed}.log", "w") as log:
        code = subprocess.run([str(python), "-m", "trailer_docking.training.cli", "curriculum", "--config", str(cfg), "--output-root", str(out)],
            cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW).returncode
    print(f"curriculum s{seed}: exit {code} after {time.time() - started:.0f} s", flush=True)
with ThreadPoolExecutor(8) as pool: list(pool.map(run, seeds))
print("all done", flush=True)
