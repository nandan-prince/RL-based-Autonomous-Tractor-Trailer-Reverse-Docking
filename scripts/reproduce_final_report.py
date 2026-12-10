"""Regenerate the final IEEE report charts, or repeat its 2D evaluation."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from math import radians
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCENARIOS = ROOT / "configs/scenarios"
NOMINAL = "20261208-1410_comparison_maneuver-feature-ladder"
NOISE = "20261205-0026_comparison_maneuver-robustness"
COMPACT_TRAINING = "20261204-1642_ppo_arc30-alignment-proximity-run-1-of-1"
YARD_TRAINING = "20261204-1235_ppo_yardman8-q-s0-run-1-of-1"
GROUPS = {"open": "Open yard", "obst": "Obstacles", "hard": "Hard layouts"}
METHODS = {
    "p1": ("b0r", "ppo", "ladder_b0r_fixed_speed_new_reward"),
    "p2": ("b3", "ppo", "ladder_b3_obstacle_training"),
    "nmpc": ("b2", "nmpc", None),
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def noise_settings():
    path = ROOT / "configs/experiments" / f"{NOISE}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))["conditions"]
    return {"L0": (0, 0, 0), **data["measurement_noise"]}, data[
        "measurement_filter_gain"
    ]["filtered"]


def nominal_table(output):
    rows = read_rows(RESULTS / NOMINAL / "episodes_test.csv")
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Scenario & Policy 1 & Policy 2 & NMPC \\",
        r"\midrule",
    ]
    for condition, label in GROUPS.items():
        values = []
        for rung, method, _ in METHODS.values():
            group = [
                row
                for row in rows
                if (row["condition"], row["rung"], row["method"])
                == (condition, rung, method)
            ]
            assert sorted(int(row["seed"]) for row in group) == list(
                range(900000, 900100)
            )
            times = [float(row["time"]) for row in group if row["success"] == "True"]
            values.append(f"{len(times)} / {mean(times):.1f}")
        print(label, *values)
        lines.append(" & ".join([label, *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "final_nominal_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def plot_noise(plt, output):
    levels, _ = noise_settings()
    raw = read_rows(RESULTS / NOISE / "episodes_noise_raw.csv")
    filtered = read_rows(RESULTS / NOISE / "episodes_noise_filtered.csv")
    fig, ax = plt.subplots(figsize=(3.47, 2.05), layout="constrained")
    for method, label, color, marker in (
        ("ppo", "Policy 2", "#205a48", "o"),
        ("nmpc", "NMPC", "#a83f29", "s"),
    ):
        docks = []
        for level in levels:
            source, condition = (
                (raw, "noise-L0") if level == "L0" else (filtered, f"filtered-{level}")
            )
            group = [
                row
                for row in source
                if (row["condition"], row["case"], row["method"])
                == (condition, "heldout", method)
            ]
            assert sorted(int(row["seed"]) for row in group) == list(
                range(820000, 820100)
            )
            docks.append(sum(row["success"] == "True" for row in group))
        print(label, "noise docks:", docks)
        ax.plot(list(levels), docks, marker=marker, color=color, label=label)
        ax.annotate(
            str(docks[-1]),
            (5, docks[-1]),
            xytext=(4, 4),
            textcoords="offset points",
            color=color,
        )
    ax.set_xticks(
        list(levels),
        ["Exact"] + [f"{p:.2f} m\n{a:g}°" for p, a, _ in list(levels.values())[1:]],
    )
    ax.set(ylabel="Docks out of 100", ylim=(0, 107), xlim=(-0.2, 5.4))
    ax.grid(axis="y", alpha=0.24)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(output / "final_noise.pdf")
    plt.close(fig)


def plot_training(plt, output):
    import numpy as np

    compact = RESULTS / COMPACT_TRAINING / "metrics.csv"
    yard = RESULTS / YARD_TRAINING / "metrics.csv"
    fig, axes = plt.subplots(2, 2, figsize=(3.47, 2.75), layout="constrained")
    for column, (source, title) in enumerate(
        ((compact, "Compact 30°"), (yard, "Yard Policy 2"))
    ):
        rows = read_rows(source)
        steps = np.array([int(row["timesteps"]) for row in rows]) / 1e6
        success = [100 * (row["success"] == "True") for row in rows]
        metrics = ([float(row["total_reward"]) for row in rows], success)
        print(
            title,
            "first/last 100 docks:",
            sum(success[:100]) // 100,
            sum(success[-100:]) // 100,
        )
        for index, values in enumerate(metrics):
            ax = axes[index, column]
            ax.plot(
                steps[99:],
                np.convolve(values, np.full(100, 0.01), "valid"),
                color=("#205a48", "#a83f29")[index],
            )
            ax.grid(alpha=0.24)
            if index == 0:
                ax.set_title(title)
            else:
                ax.set(xlabel="Steps (millions)", ylim=(-4, 104))
    axes[0, 0].set_ylabel("Return")
    axes[1, 0].set_ylabel("Docks (%)")
    fig.savefig(output / "final_training.pdf")
    plt.close(fig)


def generate(output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image

    plt.rcParams.update(
        {
            "font.size": 7.4,
            "lines.markersize": 3.5,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    nominal_table(output)
    plot_noise(plt, output)
    plot_training(plt, output)
    campus = ROOT / "reports/presentation/figures/ltl_service_center_40"
    with Image.open(campus / "yard_terminal_overhead.png") as view:
        view.crop((190, 68, 1250, 800)).save(output / "final_campus.png")


def evaluate(args):
    from trailer_docking.controllers.configuration import ControllerConfigurations
    from trailer_docking.evaluation.scenarios import Scenario
    from trailer_docking.training.bundle import load_bundle
    from trailer_docking.training.evaluate import run_docking_test
    from trailer_docking.training.methods import nmpc_controller_factory

    levels, gain = noise_settings()
    condition = args.condition
    if condition in levels and args.method == "p1":
        raise SystemExit("The archived noise comparison uses only p2 and nmpc.")
    scenario_filename = (
        "yard_maneuver_test2_s_v1.yaml"
        if condition == "hard"
        else "yard_maneuver_heldout_p_v1.yaml"
    )
    scenario = Scenario.load(SCENARIOS / scenario_filename)
    if condition == "open":
        scenario = replace(scenario, obstacle_layouts=())
    if args.method == "p1":
        scenario = replace(scenario, planner="entry", action_mode="fixed_reverse")
    if condition in levels and condition != "L0":
        position, heading, hitch = levels[condition]
        scenario = replace(
            scenario,
            randomization=replace(
                scenario.randomization,
                measurement_noise=(position, radians(heading), radians(hitch)),
                measurement_filter_gain=gain,
            ),
        )
    policy = None
    factory = None
    bundle = METHODS[args.method][2]
    if bundle:
        policy = load_bundle(ROOT / "models" / f"{bundle}.dockpolicy.zip").load_policy()
    else:
        config = ControllerConfigurations.load(
            ROOT / "configs/controllers/maneuver_controllers_v1.yaml"
        )
        factory = nmpc_controller_factory(config.nmpc)
    with args.output.open("x", encoding="utf-8") as output:
        episodes = run_docking_test(
            scenario,
            policy,
            controller_factory=factory,
            max_episode_steps=2500 if condition == "hard" else 1500,
            seed=820000 if condition in levels else 900000,
            episodes=args.episodes,
        )
        json.dump([asdict(episode) for episode in episodes], output, indent=2)
        output.write("\n")
    docks = sum(episode.success for episode in episodes)
    print(f"{args.method} {condition}: {docks}/{len(episodes)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    figures = commands.add_parser("figures")
    figures.add_argument("--output", type=Path, default=ROOT / "paper/figures")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument(
        "--condition", choices=[*GROUPS, *noise_settings()[0]], required=True
    )
    evaluation.add_argument("--method", choices=METHODS, required=True)
    evaluation.add_argument("--episodes", type=int, default=100)
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "figures":
        generate(args.output)
    else:
        if not 1 <= args.episodes <= 100:
            parser.error("--episodes must be between 1 and 100")
        evaluate(args)


if __name__ == "__main__":
    main()
