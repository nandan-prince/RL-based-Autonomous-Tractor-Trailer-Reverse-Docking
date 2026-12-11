"""Record the matched Policy 2 and NMPC MuJoCo noise clips for the slides."""

import argparse
import csv
import subprocess
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import yaml
from export_gymnasium_gifs import encode_gif
from record_policy2_quarter_arc import replay

from trailer_docking.controllers.configuration import ControllerConfigurations
from trailer_docking.evaluation.episodes import ResolvedEpisode
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.bundle import load_bundle
from trailer_docking.training.methods import nmpc_controller_factory

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(
    "configs/experiments/20261209-2310_comparison_mujoco_noise_slide_pair.yaml"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cases = yaml.safe_load((ROOT / config["frozen_cases"]).read_text(encoding="utf-8"))
    case = next(item for item in cases if item["case"] == config["case"])
    episode = ResolvedEpisode.from_dict(case["episode"])
    scenario = Scenario.from_dict(case["scenario"])
    assert episode.seed == config["seed"]
    assert (
        list(scenario.randomization.measurement_noise)
        == config["measurement_noise_std_m_rad_rad"]
    )
    assert scenario.randomization.measurement_filter_gain == config["observer_gain"]
    bundle = load_bundle(ROOT / config["policy2_checkpoint"])
    assert (
        sha256(bundle.policy_bytes).hexdigest() == config["policy2_checkpoint_sha256"]
    )
    nmpc_config = ControllerConfigurations.load(ROOT / case["nmpc_config"]).nmpc
    paths = {
        name: ROOT / name / config["experiment_id"] for name in ("artifacts", "results")
    }
    media = (
        ROOT
        / "reports/presentation/media"
        / config.get("media_folder", "mujoco_noise_slide_pair")
    )
    if any(media.glob("*.mp4")) or any(media.glob("*.gif")):
        raise FileExistsError(f"{media}: preserve the recordings before running again")
    for directory in paths.values():
        directory.mkdir()
    media.mkdir(parents=True, exist_ok=True)

    resolved = paths["results"] / "resolved_episode.yaml"
    resolved.write_text(
        yaml.safe_dump(episode.to_dict(), sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "config": str(args.config),
        "status": "running",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "versions": {
            name: version(name) for name in ("mujoco", "gymnasium", "casadi", "torch")
        },
        "scenario_fingerprint": scenario.fingerprint,
        "episode_fingerprint": episode.episode_fingerprint,
        "nmpc_config": case["nmpc_config"],
        "seed": episode.seed,
        "obstacle_layout": episode.obstacle_layout,
        "runs": [],
    }
    manifest_path = paths["results"] / "manifest.yaml"

    def write_manifest():
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )

    write_manifest()
    try:
        for name, title, policy, factory in (
            ("nmpc", "NMPC", None, nmpc_controller_factory(nmpc_config)),
            ("policy2", "Policy 2 PPO", bundle, None),
        ):
            artifacts = paths["artifacts"] / name
            artifacts.mkdir()
            video = media / f"{name}_seed{episode.seed}_high_noise.mp4"
            render_config = {
                **config,
                "title": f"{title} · {config.get('noise_label', '0.40 m / 2°')} noise",
                "max_episode_steps": case["max_episode_steps"],
            }
            result = replay(
                scenario,
                episode,
                policy,
                render_config,
                config["backend"],
                video,
                artifacts,
                controller_factory=factory,
            )
            gif = video.with_suffix(".gif")
            result["gif_frames"] = encode_gif(video, gif)
            result["gif"] = str(gif.relative_to(ROOT))
            manifest["runs"].append({"method": name, **result})
            write_manifest()
            print(
                f"{title}: {result['outcome']}, {result['maneuver_time']:.1f} s",
                flush=True,
            )
        with (paths["results"] / "metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(manifest["runs"][0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(manifest["runs"])
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        write_manifest()


if __name__ == "__main__":
    main()
