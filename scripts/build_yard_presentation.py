"""Build the nine-minute final deck from the archived full-size yard studies."""

# ruff: noqa: RUF001

import argparse
import csv
import shutil
from pathlib import Path

from build_docking_presentation import (
    DATA,
    INK,
    LADDER_ID,
    LINE,
    MEDIA,
    MUTED,
    NOISE_ID,
    OUT,
    PALE,
    ROOT,
    RUST,
    TEAL,
    WHITE,
    box,
    caption,
    frame,
    page,
    photo,
    rgb,
    save_figure,
    text,
    write_rows,
)
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

YARD_TRAIN = "20261204-1235_ppo_yardman8-q-s0-run-1-of-1"
REPLAY = "20261209-1636_submission_gymnasium-replays"
DEMO = "yard-detour__yard-b3-obstacle-training"
CONDITIONS = {"open": "Open yard", "obst": "Obstacle layouts", "hard": "Hard layouts"}
METHODS = {
    "Policy 1": ("b0r", "ppo"),
    "Policy 2": ("b3", "ppo"),
    "NMPC": ("b2", "nmpc"),
}
FIXED_NMPC = "Fixed-speed NMPC"


def rows(experiment, name="metrics.csv"):
    with (ROOT / "results" / experiment / name).open(
        encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def table(slide, x, y, widths, row_height, values, *, highlight=()):
    grid = slide.shapes.add_table(
        len(values),
        len(widths),
        Inches(x),
        Inches(y),
        Inches(sum(widths)),
        Inches(len(values) * row_height),
    ).table
    for column, width in zip(grid.columns, widths, strict=True):
        column.width = Inches(width)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = Inches(0.07)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(
                TEAL if i == 0 else PALE if j in highlight else WHITE if i % 2 else LINE
            )
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = str(value)
            run.font.name = "Arial"
            run.font.size = Pt(16 if i == 0 else 17)
            run.font.bold = i == 0 or j in highlight
            run.font.color.rgb = rgb(WHITE if i == 0 else INK)


def nominal_data():
    archived = {
        (r["condition"], r["rung"], r["method"]): r
        for r in rows(LADDER_ID)
        if r["set"] == "test"
    }
    return {
        condition: {
            label: archived[condition, *method]
            for label, method in (*METHODS.items(), (FIXED_NMPC, ("b0", "nmpc")))
        }
        for condition in CONDITIONS
    }


def robustness_data():
    return {
        (r["condition"], r["method"]): r
        for r in rows(NOISE_ID)
        if r["method"] in ("ppo", "nmpc")
        and (r["source"] == "noise_filtered" or r["condition"] == "noise-L0")
    }


def noise_chart(data):
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(10.2, 4), layout="constrained")
    levels = ["noise-L0", *(f"filtered-L{i}" for i in range(1, 6))]
    for method, label, color in (
        ("ppo", "Policy 2 · PPO", TEAL),
        ("nmpc", "NMPC", RUST),
    ):
        docks = [int(data[level, method]["successes"]) for level in levels]
        axis.plot(range(6), docks, "o-", label=label, lw=2.5, color=f"#{color}")
        axis.annotate(
            str(docks[-1]),
            (5, docks[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            color=f"#{color}",
            va="center",
            fontweight="bold",
            fontsize=14,
        )
    axis.set(
        xlim=(-0.17, 5.29),
        ylim=(0, 108),
        xticks=range(6),
        xticklabels=[
            "Exact state",
            "0.02 m\n0.1°",
            "0.05 m\n0.25°",
            "0.10 m\n0.5°",
            "0.20 m\n1.0°",
            "0.40 m\n2.0°",
        ],
        xlabel="Noise standard deviation (position / heading and articulation)",
        ylabel="Docks out of 100",
    )
    axis.tick_params(labelsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="lower left", frameon=False, fontsize=12)
    return save_figure(figure, "yard_policy2_vs_nmpc_noise")


def training_chart():
    import numpy as np
    from matplotlib import pyplot as plt

    data = rows(YARD_TRAIN)
    steps = [int(row["timesteps"]) / 1e6 for row in data]
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 3.45), layout="constrained")
    for axis, name, label, scale in (
        (axes[0], "total_reward", "Mean episode return", 1),
        (axes[1], "success", "Docking success (%)", 100),
    ):
        values = [
            (
                int(row[name].lower() == "true")
                if name == "success"
                else float(row[name])
            )
            * scale
            for row in data
        ]
        window = 100
        average = np.convolve(values, np.ones(window) / window, mode="valid")
        axis.plot(steps[window - 1 :], average, color=f"#{TEAL}", lw=1.8)
        axis.set(xlabel="Training steps (millions)", title=label)
        if name == "success":
            axis.set_ylim(-3, 103)
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    return save_figure(figure, "yard_policy2_training")


def note_card(slide, y, heading, detail):
    box(slide, 0.68, y, 11.98, 1.05, PALE)
    text(slide, 0.89, y + 0.13, 11.48, 0.32, heading, 19, TEAL, True)
    text(slide, 0.89, y + 0.56, 11.48, 0.35, detail, 15, INK)


def build():
    nominal = nominal_data()
    noise = robustness_data()
    plot = noise_chart(noise)
    learning = training_chart()
    video = MEDIA / "yard_policy2_detour_2d.mp4"
    replay = ROOT / "artifacts" / REPLAY / "videos" / f"{DEMO}.mp4"
    if replay.is_file():
        shutil.copyfile(replay, video)
    poster = frame(video, 0.7, "yard_policy2_poster")
    docked = frame(video, 22.0, "yard_policy2_docked")
    write_rows(
        DATA / "yard_policy_comparison.csv",
        [
            {
                "scenario": condition,
                "controller": policy,
                "experiment_id": LADDER_ID,
                **result,
            }
            for condition, cell in nominal.items()
            for policy, result in cell.items()
        ],
    )
    write_rows(DATA / "yard_policy_noise.csv", list(noise.values()))
    write_rows(
        DATA / "yard_deck_figure_sources.csv",
        [
            {"figure": name, "source": source}
            for name, source in (
                ("yard_policy2_vs_nmpc_noise", f"results/{NOISE_ID}/metrics.csv"),
                ("yard_policy2_training", f"results/{YARD_TRAIN}/metrics.csv"),
                (
                    "yard_policy2_poster and yard_policy2_docked",
                    f"results/{REPLAY}/cases/{DEMO}.json",
                ),
            )
        ],
    )
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333333), Inches(7.5)
    deck.core_properties.title = "PPO and NMPC for Tractor–Trailer Docking"
    deck.core_properties.author = "Nandan Prince and Chris Pedretti"

    slide = page(
        deck,
        "Autonomous tractor–trailer docking",
        "Task and goal",
        "0:00–1:30",
        """
Our goal was to park a full-size tractor and semitrailer in a loading bay
in simulation. The trailer steers indirectly through the hitch, which
makes reverse corrections and final alignment difficult. We trained two
PPO policies. Policy 1 controls steering rate while the rig reverses at a
fixed target speed. Policy 2 controls steering and target speed and can
also pull forward. We compare both setups against a model-based NMPC
baseline in the same simulated yard. We ask how often they dock, how long
successful maneuvers take, and how Policy 2 and NMPC respond to noisy state
measurements. Success requires the trailer to be inside the bay within
25 cm longitudinally, 20 cm laterally and 3 degrees of the goal heading.
Collisions, excessive articulation and timeouts are failures.
""",
    )
    text(
        slide, 0.68, 1.79, 12.0, 0.30, "Nandan Prince & Chris Pedretti", 14, TEAL, True
    )
    text(
        slide,
        0.68,
        1.40,
        11.93,
        0.36,
        "How reliably and how quickly can PPO and NMPC dock in the same yard?",
        18,
        INK,
    )
    photo(slide, poster, 0.66, 2.17, 7.43, 4.23)
    box(slide, 8.32, 2.18, 4.35, 4.07, PALE)
    text(slide, 8.54, 2.38, 3.87, 0.38, "When is the trailer docked?", 20, TEAL, True)
    text(
        slide,
        8.54,
        3.07,
        3.82,
        2.35,
        "Inside the loading bay\n\n"
        "Within 25 cm longitudinal, 20 cm lateral and 3° heading\n\n"
        "Collision- and jackknife-free",
        17,
    )
    caption(
        slide,
        "Full-size shared yard simulation. Simulated ground truth scores each dock.",
    )

    slide = page(
        deck,
        "How the controllers drive the same rig",
        "Method and implementation",
        "1:30–3:00",
        """
We built the 2D kinematic vehicle and Gymnasium task, reference generation,
the observation and reward code, and a repeatable evaluation runner.
A scenario supplies the bay, start pose, and obstacle layout. Policy 1 uses
a predefined entry reference. Policy 2 and maneuver NMPC use Hybrid A*
routes with forward and reverse segments. The controllers receive the
state and reference. PPO maps relative errors and preview samples to its
next action. NMPC predicts future states using the kinematic model, solves
for constrained actions, and replans each control step. Both drive the
same plant with steering, speed and articulation limits. The runner checks
the trailer pose and safety events from the simulator state. In the noise
experiment a shared observer sits between measured state and controller.
""",
    )
    steps = (
        ("Yard and route", "Start, bay and obstacles\nEntry path or Hybrid A*"),
        (
            "State and reference",
            "Pose, hitch angle, speed\nTracking errors and preview",
        ),
        ("Controller", "PPO policy or\nreceding-horizon NMPC"),
        ("Plant and scoring", "Kinematic tractor–trailer\nDock and failure events"),
    )
    for i, (heading, detail) in enumerate(steps):
        x = 0.67 + 3.04 * i
        box(slide, x, 2.12, 2.89, 2.30, PALE)
        text(slide, x + 0.13, 2.37, 2.63, 0.39, heading, 16, TEAL, True)
        text(slide, x + 0.13, 3.01, 2.63, 1.12, detail, 15)
    text(
        slide,
        0.71,
        5.05,
        11.92,
        0.84,
        "PPO learns from simulation. NMPC optimizes online using the vehicle model.",
        20,
        INK,
        True,
    )
    caption(slide, "Each step returns the new vehicle state to the controller.")

    slide = page(
        deck,
        "Two trained PPO policies",
        "Method and implementation",
        "3:00–4:30",
        """
PPO lets us learn a feedback policy directly from task rewards and use
one forward pass at evaluation. NMPC gives a strong model-based
comparison for the same articulated vehicle. Policy 1 is the selected
B0r checkpoint. It learns steering alone with fixed reverse at half a
meter per second on a predefined entry path. Policy 2 is the selected
variant-Q checkpoint, B3. It outputs steering rate and signed target
speed, follows Hybrid A* paths, and saw obstacles in training. Both use
the same yard reward family: reward progress and a dock, penalize
misalignment, elapsed time, and unsafe events. The policies were trained
separately for about two million simulator steps each. The table in
results compares complete controller setups because the route source
and training layouts also differ. Policy 2 is the same checkpoint used
in the nominal table, the demo and the noise sweep.
""",
    )
    table(
        slide,
        0.67,
        1.87,
        (2.85, 4.55, 4.58),
        0.65,
        [
            ("", "Policy 1 · Fixed reverse", "Policy 2 · Variable speed"),
            ("Outputs", "Steering rate", "Steering rate + target speed"),
            ("Speed authority", "Fixed at −0.50 m/s", "−1.00 to +2.00 m/s"),
            ("Reference", "Predefined entry route", "Hybrid A* planned route"),
            ("Training layouts", "Open yard", "Open yard and obstacles"),
        ],
        highlight=(2,),
    )
    text(
        slide,
        0.69,
        5.53,
        11.98,
        0.55,
        "Reward favors progress and docking and penalizes tracking error and failures.",
        16,
        INK,
        True,
    )
    caption(
        slide, "Selected B0r and variant-Q/B3 checkpoints. Same full-size 2D plant."
    )

    slide = page(
        deck,
        "Demo: Policy 2 docks around an obstacle",
        "Demo",
        "4:30–5:30",
        """
Play the 2D clip. The green route in the overview shows the planned
maneuver and the red trail shows the trailer's actual path. Watch for
the forward pull-up to create room, then the change into reverse and the
final straightening of the trailer. Both steering and speed come from
the same Policy 2 checkpoint that we evaluate next. The 4x video takes
about 23 seconds. This replay illustrates a maneuver; the next slides
show performance over 100 starts per condition.
""",
    )
    slide.shapes.add_movie(
        str(video),
        Inches(0.68),
        Inches(1.69),
        Inches(8.92),
        Inches(5.02),
        poster_frame_image=str(poster),
        mime_type="video/mp4",
    )
    box(slide, 9.79, 2.18, 2.89, 3.25, PALE)
    text(slide, 9.99, 2.44, 2.48, 0.34, "Watch the trailer", 18, TEAL, True)
    text(
        slide,
        9.99,
        3.08,
        2.41,
        2.0,
        "Pull forward for clearance\n\n"
        "Reverse along the planned route\n\nStraighten into the bay",
        16,
    )

    slide = page(
        deck,
        "Docking success and maneuver time",
        "Experiments and results",
        "5:30–6:32",
        """
This table uses the same sampled starts and layouts for the three
controllers, 100 per condition. Each cell shows docks and mean simulated
time among successful episodes. In the open yard both PPO policies
docked 100 times. Policy 2 averaged 52 seconds versus 73 for Policy 1,
about 29 percent faster. The same 100 starts succeeded for both policies.
On hard layouts Policy 2 docked 84 times while NMPC got 94. The table
captures complete setups, with differences in speed authority, route
source and the layouts seen in training. The time values describe each
controller's successes, so on hard layouts they summarize different
subsets. NMPC is the maneuver baseline with Hybrid A* here.
""",
    )
    values = [("Shared 2D test", "Policy 1 · PPO", "Policy 2 · PPO", "Maneuver NMPC")]
    for key, label in CONDITIONS.items():
        cells = []
        for method in METHODS:
            result = nominal[key][method]
            cells.append(
                f"{result['successes']}/{result['episodes']}   ·   "
                f"{float(result['mean_time_s_successes']):.1f} s"
            )
        values.append((label, *cells))
    text(
        slide,
        0.68,
        1.63,
        11.98,
        0.38,
        "Docks out of 100  ·  Mean time among successful maneuvers",
        17,
        MUTED,
    )
    table(slide, 0.68, 2.23, (3.12, 2.96, 2.96, 2.94), 0.68, values, highlight=(2,))
    text(
        slide,
        0.69,
        5.48,
        11.98,
        0.66,
        "Open yard: both PPO policies docked 100/100. Policy 2 took 29% less time.",
        19,
        TEAL,
        True,
    )
    caption(
        slide,
        "Shared physical starts and layouts per row. Policy 1 uses its entry route.",
    )

    slide = page(
        deck,
        "Policy 2 docked more often under strong noise",
        "Experiments and results",
        "6:32–7:30",
        """
For this separate development sweep we replayed 100 paired trials per
setting on four yard layouts. Starting at exact state, both scored near
100. Then we added zero-mean Gaussian noise at each step to measured
tractor position, heading and hitch angle. Both methods used the same
fixed-gain observer at levels one through five. The controllers stayed
close at low noise. With 0.40 meter position noise and 2 degree angle
noise, Policy 2 completed 70 docks against 18 for NMPC, a 52-point gap.
This is evidence for the tested observer and noise conditions. The
fixed-speed PPO did not enter this noise sweep.
""",
    )
    text(
        slide,
        0.68,
        1.55,
        11.98,
        0.37,
        "100 paired starts per level • same fixed-gain observer at all noisy settings",
        16,
        MUTED,
    )
    photo(slide, plot, 0.68, 1.99, 11.98, 4.31)
    caption(
        slide,
        "Exact state: 100 vs. 99. Strongest noise: 70 vs. 18. Policy 1 was untested.",
    )

    slide = page(
        deck,
        "Where each approach worked and broke down",
        "What we learned",
        "7:30–9:00",
        """
First, velocity authority is useful, and the selected Policy 2 system
docked faster on all open-yard starts. The route source and obstacle
training also changed, so the main table compares systems. Second, prefer
the full metric picture. NMPC docked on 94 hard-layout starts against 84
for Policy 2, even though the successful Policy 2 maneuvers were faster.
Third, observation quality changed the ordering in the robustness sweep.
At the strongest noise level, NMPC had 81 timeouts. PPO docked more
often but had 30 collisions. That matters for how we interpret the
robustness result. A deployment-oriented follow-up would use realistic
sensor traces and evaluate a stronger estimator with the controllers.
Our evidence today comes from deterministic simulation with selected
checkpoints. Hand over for the shared Q&A and transition.
""",
    )
    note_card(
        slide,
        1.82,
        "Policy 2 completed open-yard docks faster",
        "52.1 s vs. 73.1 s for Policy 1, with both docking on the same 100 starts.",
    )
    note_card(
        slide,
        3.19,
        "NMPC docked more often on hard layouts",
        "94/100 vs. 84/100 for Policy 2, despite longer times among successful docks.",
    )
    note_card(
        slide,
        4.56,
        "Strong noise changed the ranking",
        "Policy 2 docked 70/100 vs. 18/100 for NMPC, with 30 Policy 2 collisions.",
    )
    caption(
        slide,
        "Results are for the selected checkpoints and evaluated 2D simulator settings.",
    )

    slide = page(
        deck,
        "Comparison by controller configuration",
        "Q&A backup",
        "Backup",
        """
Fixed-speed NMPC used the predefined entry reference, like Policy 1.
Maneuver NMPC used Hybrid A*, like Policy 2. All numbers are counts over
100 shared physical starts in each row. Episodes can also end through
jackknifing or leaving the workspace. Policy 1 was not tested with noise.
""",
    )
    columns = ("Policy 1", FIXED_NMPC, "Policy 2", "NMPC")
    counts = [("Shared 2D test", *columns[:-1], "Maneuver NMPC")]
    for condition, name in CONDITIONS.items():
        cells = []
        for method in columns:
            result = nominal[condition][method]
            cells.append(
                " / ".join(
                    result[field]
                    for field in ("successes", "n_collision", "n_time_limit")
                )
            )
        counts.append((name, *cells))
    text(
        slide,
        0.68,
        1.65,
        11.98,
        0.38,
        "Docks / collisions / timeouts · 100 starts per row",
        17,
        MUTED,
    )
    table(
        slide, 0.68, 2.25, (2.57, 2.20, 2.43, 2.20, 2.58), 0.70, counts, highlight=(3,)
    )
    caption(slide, "Policy 1 uses the fixed entry reference. Policy 2 uses Hybrid A*.")

    slide = page(
        deck,
        "Policy 2 training in the full-size yard",
        "Q&A backup",
        "Backup",
        "Both panels use the archived variant-Q seed 0 training record. "
        "The main comparison uses held-out docking trials.",
    )
    photo(slide, learning, 0.68, 1.92, 11.98, 4.20)
    caption(
        slide,
        "Trailing 100 completed episodes. Policy 2 · variant Q / B3 · training seed 0.",
    )

    slide = page(
        deck,
        "Policy 2 obstacle maneuver stills",
        "Q&A backup",
        "Backup",
        "Use these frames as a fallback if the embedded MP4 does not play.",
    )
    photo(slide, poster, 0.68, 2.01, 5.86, 3.30)
    photo(slide, docked, 6.80, 2.01, 5.86, 3.30)
    text(slide, 0.70, 5.47, 5.82, 0.38, "Approach", 17, TEAL, True)
    text(slide, 6.82, 5.47, 5.82, 0.38, "Trailer docked", 17, TEAL, True)
    caption(slide, "Gymnasium 2D replay, seed 500000, Policy 2 (variant Q / B3).")
    return deck


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT / "Autonomous Trailer Docking.pptx"
    )
    args = parser.parse_args()
    build().save(args.output)
