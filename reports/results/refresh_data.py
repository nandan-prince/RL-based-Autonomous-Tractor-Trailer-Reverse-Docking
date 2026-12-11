"""Refresh the browser-readable snapshot while preserving experiment files."""

import csv
import json
from pathlib import Path

import yaml

PAGE = Path(__file__).resolve().parent
ROOT = PAGE.parents[1]
REPLAY = ROOT / "results/20261209-1636_submission_gymnasium-replays"
ROBUSTNESS = ROOT / "results/20261205-0026_comparison_maneuver-robustness"
PRESENTATION = ROOT / "reports/presentation/data"


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def noise_counts() -> list[dict]:
    config_path = ROOT / "configs/experiments" / (ROBUSTNESS.name + ".yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    levels = {"noise-L0": (0, 0, 0)}
    levels.update(
        {
            f"filtered-{key}": value
            for key, value in config["conditions"]["measurement_noise"].items()
        }
    )
    archived = [
        row
        for row in csv_rows(ROBUSTNESS / "metrics.csv")
        if (row["source"], row["condition"]) == ("noise_raw", "noise-L0")
        or row["source"] == "noise_filtered"
    ]
    out = []
    for condition, (position, heading, hitch) in levels.items():
        scores = {
            row["method"]: row for row in archived if row["condition"] == condition
        }
        nmpc, ppo = scores["nmpc"], scores["ppo"]
        assert ppo["episodes"] == nmpc["episodes"]
        out.append(
            {
                "level": condition.split("-")[-1],
                "position": position,
                "heading": heading,
                "hitch": hitch,
                "trials": int(ppo["episodes"]),
                "ppo": int(ppo["successes"]),
                "nmpc": int(nmpc["successes"]),
            }
        )
    return out


def main() -> None:
    catalog = yaml.safe_load(
        (ROOT / "models/best_policies/catalog.yaml").read_text(encoding="utf-8")
    )
    groups = (
        "compact-matched",
        "compact-showcase",
        "yard-open",
        "yard-stress",
        "yard-noise-probe",
    )
    rows = csv_rows(REPLAY / "metrics.csv")
    rows.sort(key=lambda row: (groups.index(row["group"]), row["case"], row["method"]))
    keys = (
        "group",
        "case",
        "method",
        "outcome",
        "maneuver_time",
        "final_dock_distance_m",
        "path_mae_m",
        "episode_seed",
        "video",
        "tracking_csv",
    )
    yard = csv_rows(PRESENTATION / "yard_feature_study_metrics.csv")
    policy_keys = (
        "artifact",
        "training_scenario",
        "source",
        "action_size",
        "observation_size",
    )
    data = {
        "replays": [{key: row[key] for key in keys} for row in rows],
        "noise": noise_counts(),
        "ladder": [
            row for row in yard if row["set"] == "test" and row["method"] == "ppo"
        ],
        "policies": {
            name: {key: policy[key] for key in policy_keys}
            for name, policy in catalog["policies"].items()
        },
        "missing": catalog["missing"],
    }
    output = (
        "window.resultsData = " + json.dumps(data, ensure_ascii=False, indent=2) + ";\n"
    )
    (PAGE / "data.js").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
