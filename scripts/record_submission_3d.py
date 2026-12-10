"""Freeze the submission matrix and replay it in Gymnasium or MuJoCo."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from math import degrees
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.evaluation.episodes import ResolvedEpisode, resolve_episode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.environment import FRAME_INTERVAL, ScenarioDockingEnv
from trailer_docking.training.evaluate import (
    policy_action_size,
    policy_observation_size,
    run_docking_test,
)
from trailer_docking.training.methods import nmpc_controller_factory

DEFAULT = Path("configs/experiments/20261209-1636_submission_mujoco-replays.yaml")
CATALOG = Path("models/best_policies")
COMPACT_NMPC = Path("configs/controllers/baseline_controllers_v1.yaml")
YARD_NMPC = Path("configs/controllers/maneuver_controllers_v1.yaml")
PLAYBACK = 4


def read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, value: Any) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def make_plan(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundles = {name: load_bundle(path) for name, path in config["policies"].items()}
    catalog = {
        name: {
            "artifact": f"{name}.dockpolicy.zip",
            "source_file": config["policies"][name],
            "source": bundle.metadata.get("source"),
            "training_scenario": bundle.scenario.name,
            "training_specification_matches": bundle.fingerprint_matches,
            "bundle_sha256": digest(bundle.path),
            "checkpoint_sha256": sha256(bundle.policy_bytes).hexdigest(),
            "observation_size": policy_observation_size(bundle.policy_bytes),
            "action_size": policy_action_size(bundle.policy_bytes),
        }
        for name, bundle in bundles.items()
    }
    cases: list[dict[str, Any]] = []

    def add(
        name: str,
        group: str,
        scenario: Scenario,
        episode: ResolvedEpisode,
        methods: list[str],
        steps: int | None = None,
    ) -> None:
        if scenario.fingerprint != episode.scenario_fingerprint:
            raise ValueError(f"{name}: archived scenario fingerprint changed")
        with ScenarioDockingEnv(scenario, backend="2d") as env:
            action_size = int(np.prod(env.action_space.shape))
            observation_size = int(np.prod(env.observation_space.shape))
        for method in methods:
            if method == "nmpc":
                continue
            policy = catalog[method]
            if (action_size, observation_size) != (
                policy["action_size"],
                policy["observation_size"],
            ):
                raise ValueError(f"{name}: {method} incompatible with replay interface")
        cases.append(
            {
                "case": name,
                "group": group,
                "scenario": scenario.to_dict(),
                "episode": episode.to_dict(),
                "methods": methods,
                "max_episode_steps": steps,
                "nmpc_config": str(
                    YARD_NMPC if scenario.action_mode == "maneuver" else COMPACT_NMPC
                ),
            }
        )

    archive = config["archive_revision"]
    compact = yaml.safe_load(
        subprocess.check_output(
            ["git", "show", f"{archive}:{config['compact_matrix']}"], text=True
        )
    )
    for item in compact["cases"]:
        scenario = Scenario.from_dict(item["scenario"])
        for frozen in item["resolved_episodes"]:
            episode = ResolvedEpisode.from_dict(frozen)
            add(
                f"compact-{scenario.name}-{item['start']}",
                "compact-matched",
                scenario,
                episode,
                ["compact-arc90-final", "nmpc"],
                compact["max_episode_steps"],
            )
    for name, method, seed in config["compact_showcases"]:
        bundle = bundles[method]
        scenario = bundle.scenario
        add(
            f"showcase-{name}",
            "compact-showcase",
            scenario,
            resolve_episode(scenario, seed),
            [method],
            bundle.max_episode_steps,
        )

    open_spec = config["yard_open"]
    open_yard = replace(Scenario.load(open_spec["scenario"]), obstacle_layouts=())
    for cell in open_spec["conditions"]:
        name = f"yard-open-{cell['action']}-{cell['planner']}"
        scenario = replace(
            open_yard,
            name=name,
            action_mode=cell["action"],
            planner=cell["planner"],
        )
        add(
            name,
            "yard-open",
            scenario,
            resolve_episode(scenario, open_spec["seed"]),
            cell["methods"],
        )
    for cell in config["yard_cases"]:
        scenario = Scenario.load(cell["scenario"])
        add(
            cell["name"],
            "yard-stress",
            scenario,
            resolve_episode(scenario, cell["seed"]),
            cell["methods"],
        )
    probes = config["noise_probes"]
    clean = Scenario.load(probes["scenario"])
    noisy = replace(
        clean,
        randomization=replace(
            clean.randomization,
            measurement_noise=tuple(probes["high_noise_std"]),
            measurement_filter_gain=probes["filter_gain"],
        ),
    )
    for seed in probes["seeds"]:
        a, b = resolve_episode(clean, seed), resolve_episode(noisy, seed)
        if (a.tractor_pose, a.trailer_yaw, a.reference_path, a.obstacle_layout) != (
            b.tractor_pose,
            b.trailer_yaw,
            b.reference_path,
            b.obstacle_layout,
        ):
            raise ValueError("noise changed the physical replay conditions")
        add(f"noise-clean-{seed}", "yard-noise-probe", clean, a, probes["methods"])
        add(f"noise-high-{seed}", "yard-noise-probe", noisy, b, probes["methods"])
    return catalog, cases


def prepare(config: dict[str, Any], artifacts: Path, results: Path) -> None:
    catalog, cases = make_plan(config)
    if artifacts.exists() or results.exists():
        raise FileExistsError("use a fresh experiment ID, or run an existing plan")
    for folder in ("videos", "scenes", "tracking"):
        (artifacts / folder).mkdir(parents=True)
    (results / "cases").mkdir(parents=True)
    CATALOG.mkdir(parents=True, exist_ok=True)
    for entry in catalog.values():
        target = CATALOG / entry["artifact"]
        if target.exists():
            if digest(target) != entry["bundle_sha256"]:
                raise ValueError(
                    f"catalog file already exists with different weights: {target}"
                )
        else:
            shutil.copyfile(entry["source_file"], target)
    write_yaml(
        CATALOG / "catalog.yaml",
        {
            "selection": "Archived compact selections and six shipped yard rungs",
            "policies": catalog,
            "missing": config["missing"],
        },
    )
    write_yaml(results / "resolved_cases.yaml", cases)
    input_files = {Path(__file__), COMPACT_NMPC, YARD_NMPC}
    for case in cases:
        input_files.update(
            Path(case["scenario"][key])
            for key in ("vehicle_path", "dock_path", "task_path")
        )
    write_yaml(
        results / "manifest.yaml",
        {
            "experiment_id": config["experiment_id"],
            "status": "prepared",
            "backend": "3d",
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "versions": {
                pkg: version(pkg) for pkg in ("mujoco", "casadi", "numpy", "torch")
            },
            "inputs_sha256": {str(path): digest(path) for path in sorted(input_files)},
            "catalog": str(CATALOG / "catalog.yaml"),
            "resolved_cases": "resolved_cases.yaml",
            "videos": str(artifacts / "videos"),
            "scenes": str(artifacts / "scenes"),
            "expected_runs": sum(len(case["methods"]) for case in cases),
            "noise_evidence_2d": config["noise_evidence"],
            "interpretation": "Selected visual replays and paired 3D probes.",
        },
    )
    print(
        f"Prepared {len(catalog)} policies, {len(cases)} cases in {results}", flush=True
    )


def record_job(
    case: dict[str, Any],
    method: str,
    artifacts: Path,
    results: Path,
    backend: str,
) -> dict[str, Any]:
    key = f"{case['case']}__{method}"
    receipt = results / "cases" / f"{key}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if not Path(saved["video"]).is_file():
            raise FileNotFoundError(f"{key}: receipt exists but video is missing")
        return saved

    scenario = Scenario.from_dict(case["scenario"])
    episode = ResolvedEpisode.from_dict(case["episode"])
    bundle = (
        None if method == "nmpc" else load_bundle(CATALOG / f"{method}.dockpolicy.zip")
    )
    factory = (
        nmpc_controller_factory(ControllerConfigurations.load(case["nmpc_config"]).nmpc)
        if bundle is None
        else None
    )
    video = artifacts / "videos" / f"{key}.mp4"
    scene = artifacts / "scenes" / f"{key}.xml"
    track = artifacts / "tracking" / f"{key}.csv"
    if any(path.exists() for path in (video, scene, track)):
        raise FileExistsError(
            f"{key}: partial outputs exist; preserve them before a retry"
        )
    dt = scenario.build().vehicle.timing.controller_period
    heading, body = ImageFont.load_default(size=18), ImageFont.load_default(size=15)
    state: Any = None
    env: Any = None
    last_frame: Any = None
    states = []

    def open_env(*args: Any, **kwargs: Any) -> ScenarioDockingEnv:
        nonlocal env
        env = ScenarioDockingEnv(*args, **kwargs)
        return env

    def on_state(value: Any) -> None:
        nonlocal state
        if backend == "2d":
            states.append(value)
        elif state is None:
            scene.write_text(env.task_env.simulator.xml, encoding="utf-8")
        state = value

    def decorate(frame: Any, status: str) -> np.ndarray:
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 55), fill="#142130")
        draw.text((12, 5), f"{method} | MuJoCo", font=heading, fill="white")
        draw.text(
            (12, 30),
            f"{case['case']} | seed {episode.seed} | {PLAYBACK}x",
            font=body,
            fill="#d8e6f3",
        )
        draw.rectangle(
            (0, image.height - 32, image.width, image.height), fill="#142130"
        )
        note = (
            f"{status} | t={state.simulation_time:.1f}s | "
            f"hitch {degrees(state.articulation_angle):+.1f} deg"
        )
        draw.text((12, image.height - 25), note, font=body, fill="white")
        return np.asarray(image)

    def replay(on_frame: Any = None) -> Any:
        (result,) = run_docking_test(
            scenario,
            None if bundle is None else bundle.load_policy(),
            resolved_episodes=(episode,),
            seed=episode.seed,
            backend=backend,
            max_episode_steps=case["max_episode_steps"],
            controller_factory=factory,
            environment_factory=open_env,
            on_state=on_state,
            on_frame=on_frame,
            tracking_csv=track,
        )
        return result

    if backend == "2d":
        from submission_topdown import record_topdown

        result = replay()
        record_topdown(
            video,
            env,
            states,
            episode.reference_path.points,
            f"Gymnasium 2D · {method}",
            f"{case['case']}  •  Seed {episode.seed}  •  {PLAYBACK}x playback",
            "Docked" if result.success else result.outcome,
            PLAYBACK,
        )
    else:
        with MP4Recorder(video, fps=PLAYBACK / (FRAME_INTERVAL * dt)) as recorder:

            def on_frame(frame: Any) -> None:
                nonlocal last_frame
                last_frame = frame
                recorder.append(decorate(frame, "Driving"))

            result = replay(on_frame)
            recorder.append(
                decorate(last_frame, "Docked" if result.success else result.outcome)
            )
            recorder.hold_last(2.0)
    entry = {
        "case": case["case"],
        "group": case["group"],
        "method": method,
        "backend": backend,
        "action_mode": scenario.action_mode,
        "planner": scenario.planner,
        "scene_sha256": digest(scene) if backend == "3d" else None,
        "scene": str(scene) if backend == "3d" else None,
        "tracking_csv": str(track),
        "video": str(video),
        **result.to_dict(),
    }
    receipt.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    return entry


def run(artifacts: Path, results: Path, workers: int, backend: str) -> None:
    cases = read_yaml(results / "resolved_cases.yaml")
    manifest_path = results / "manifest.yaml"
    manifest = read_yaml(manifest_path)
    if manifest["status"] == "complete":
        raise FileExistsError("completed evidence package is immutable")
    manifest["status"] = "running"
    manifest["replay_runner_sha256"] = digest(Path(__file__))
    write_yaml(manifest_path, manifest)
    rows, failures = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(record_job, case, method, artifacts, results, backend): (
                case["case"],
                method,
            )
            for case in cases
            for method in case["methods"]
        }
        for future in as_completed(pending):
            case_name, method = pending[future]
            try:
                row = future.result()
            except (
                Exception
            ) as error:  # One failed replay must not discard completed ones.
                failures[f"{case_name}__{method}"] = repr(error)
                print(f"{case_name} {method}: ERROR {error}", flush=True)
                continue
            rows.append(row)
            print(
                f"{case_name} {method}: {row['outcome']} ({row['steps']} steps)",
                flush=True,
            )
    if rows:
        write_csv(
            results / "metrics.csv",
            sorted(rows, key=lambda r: (r["case"], r["method"])),
        )
    summary = {
        "recorded_runs": len(rows),
        "expected_runs": manifest["expected_runs"],
        "failures": failures,
        "docks": sum(row["success"] for row in rows),
    }
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    manifest.update(status="partial" if failures else "complete", **summary)
    write_yaml(manifest_path, manifest)
    if failures:
        raise SystemExit(1)


def prepare_gymnasium(config: dict[str, Any], artifacts: Path, results: Path) -> None:
    source = Path("results") / config["experiment_id"]
    if artifacts.exists() or results.exists():
        raise FileExistsError("use a fresh experiment ID, or run an existing plan")
    for folder in ("videos", "tracking"):
        (artifacts / folder).mkdir(parents=True)
    (results / "cases").mkdir(parents=True)
    frozen = source / "resolved_cases.yaml"
    shutil.copyfile(frozen, results / frozen.name)
    manifest = read_yaml(source / "manifest.yaml")
    manifest.pop("scenes")
    manifest.update(
        experiment_id=config["gymnasium_experiment_id"],
        backend="2d",
        status="prepared",
        versions={
            pkg: version(pkg)
            for pkg in ("gymnasium", "casadi", "numpy", "torch", "matplotlib")
        },
        videos=str(artifacts / "videos"),
        tracking=str(artifacts / "tracking"),
        frozen_source=str(frozen),
        frozen_sha256=digest(frozen),
        interpretation="Selected Gymnasium video replays and paired two-seed probes.",
    )
    write_yaml(results / "manifest.yaml", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--backend", choices=("2d", "3d"), default="2d")
    args = parser.parse_args()
    config = read_yaml(args.config)
    identifier = config[
        "gymnasium_experiment_id" if args.backend == "2d" else "experiment_id"
    ]
    artifacts = Path("artifacts") / identifier
    results = Path("results") / identifier
    if args.prepare:
        action = prepare_gymnasium if args.backend == "2d" else prepare
        action(config, artifacts, results)
    else:
        if args.backend == "3d":
            parser.error(
                "final MuJoCo recording is pending yard design and camera selection"
            )
        run(artifacts, results, args.workers, args.backend)


if __name__ == "__main__":
    main()
