"""Screen a bounded seed set for a labeled MuJoCo illustration of noisy docking."""

import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import yaml

from trailer_docking.evaluation.episodes import resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.evaluate import run_docking_test

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(
    "configs/experiments/20261209-2325_comparison_mujoco_noise_demo_search.yaml"
)


def load_yaml(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def replay(seed, case, source, archived):
    scenario = Scenario.from_dict(case["scenario"])
    episode = resolve_episode(scenario, seed)
    bundle = load_bundle(ROOT / source["policy2_checkpoint"])
    assert (
        sha256(bundle.policy_bytes).hexdigest() == source["policy2_checkpoint_sha256"]
    )
    assert episode.obstacle_layout == int(archived["layout"])
    (result,) = run_docking_test(
        scenario,
        bundle.load_policy(),
        backend="3d",
        resolved_episodes=(episode,),
        max_episode_steps=case["max_episode_steps"],
    )
    print(f"{seed}: {result.outcome}, {result.steps} steps", flush=True)
    return {
        "seed": seed,
        "outcome": result.outcome,
        "docked": result.success,
        "steps": result.steps,
        "time_s": result.maneuver_time,
        "episode_fingerprint": episode.episode_fingerprint,
        "archived_2d_fingerprint": archived["episode_fingerprint"],
        "episode": episode.to_dict(),
    }


def main():
    config = load_yaml(CONFIG)
    source = load_yaml(config["source_config"])
    case = next(
        item
        for item in load_yaml(source["frozen_cases"])
        if item["case"] == source["case"]
    )
    with (ROOT / config["archived_trials"]).open(encoding="utf-8", newline="") as file:
        trials = {
            (int(row["seed"]), row["method"]): row
            for row in csv.DictReader(file)
            if row["condition"] == config["condition"]
        }
    seeds = sorted(
        seed
        for (seed, method), trial in trials.items()
        if seed >= config["first_candidate_seed"]
        and method == "ppo"
        and trial["success"] == "True"
        and trials[seed, "nmpc"]["success"] == "False"
    )[: config["max_candidates"]]
    output = ROOT / "results" / config["experiment_id"]
    output.mkdir()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(replay, seed, case, source, trials[seed, "ppo"])
            for seed in seeds
        ]
        rows = [future.result() for future in futures]
    selected = next((row for row in rows if row["docked"]), None)
    if selected:
        chosen = dict(case)
        chosen.update(
            case=f"noise-high-{selected['seed']}", episode=selected["episode"]
        )
        (output / "selected_case.yaml").write_text(
            yaml.safe_dump([chosen], sort_keys=False), encoding="utf-8"
        )
    brief = [{k: v for k, v in row.items() if k != "episode"} for row in rows]
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(brief[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(brief)
    (output / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "status": "complete",
                "config": str(CONFIG),
                "candidate_count": len(rows),
                "selected_seed": selected["seed"] if selected else None,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
