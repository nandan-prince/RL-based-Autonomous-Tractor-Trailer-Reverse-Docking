"""Rebuild the earlier compact study deck and its reusable figures."""

# ruff: noqa: RUF001

import csv
import io
import json
import shutil
from pathlib import Path
from subprocess import check_output, run

import imageio_ffmpeg
import matplotlib
import numpy as np
import yaml
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "artifacts/controller-worktree"
OUT = ROOT / "reports/presentation"
FIG = OUT / "figures"
MEDIA = OUT / "media"
DATA = OUT / "data"
ARCHIVE = "d97baaa"
TRAIN_ID = "20261204-2326_ppo_arc90-full-rig-mirrored-run-1-of-1"
ARC30_ID = "20261204-1642_ppo_arc30-alignment-proximity-run-1-of-1"
COMPARE_ID = "20261205-0213_comparison_ppo-docking-baseline-pilot"
NMPC_ID = "20261205-0159_comparison_docking-baseline-pilot-exact-mirrors"
LADDER_ID = "20261208-1410_comparison_maneuver-feature-ladder"
YARD_ID = "20261205-1837_comparison_maneuver-final-test"
NOISE_ID = "20261205-0026_comparison_maneuver-robustness"
COMPACT_SPEED_ID = "20261209-1605_ppo_compact-signed-speed-mixed-v1"
COMPACT_SPEED_CURVES = (
    ROOT / "reports/presentation" / COMPACT_SPEED_ID / "mixed_learning_curves.png"
)
REWARD_CONFIG = "configs/environments/gymnasium_open_arc_alignment_proximity_v1.yaml"
REVERSE_CLIP = (
    SNAP
    / "artifacts"
    / TRAIN_ID
    / "videos"
    / "arc90_original_seed200002_landscape_2d.mp4"
)
OBSTACLE_CLIP = (
    SNAP / "reports/maneuver_demo/PPO_3D-MuJoCo_90deg-start_blocked-route.mp4"
)
INK, MUTED, TEAL, RUST = "172B2B", "475E5C", "205A48", "A83F29"
PALE, LINE, WHITE, WARM = "EAF2EE", "D7E4DE", "FFFFFF", "F7ECE6"


def archived(path):
    return check_output(
        ["git", "-C", str(SNAP), "show", f"{ARCHIVE}:{path}"], text=True
    )


def rows_from(text):
    return list(csv.DictReader(io.StringIO(text)))


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rgb(value):
    return RGBColor.from_string(value)


def text(slide, x, y, width, height, value, size=18, color=INK, bold=False, align=None):
    shape = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(width), Inches(height)
    )
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(0)
        if align is not None:
            p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)


def box(slide, x, y, width, height, fill):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()


def photo(slide, path, x, y, w, h):
    with Image.open(path) as img:
        ratio = min(w / img.width, h / img.height)
        iw, ih = img.width * ratio, img.height * ratio
    slide.shapes.add_picture(
        str(path),
        Inches(x + (w - iw) / 2),
        Inches(y + (h - ih) / 2),
        Inches(iw),
        Inches(ih),
    )


def page(deck, title, section, time, script):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    text(slide, 0.64, 0.34, 10.9, 0.29, section.upper(), 12, TEAL, True)
    text(slide, 0.64, 0.77, 12.02, 0.78, title, 31, INK, True)
    box(slide, 0.65, 7.02, 12.03, 0.020, LINE)
    text(
        slide,
        0.66,
        7.12,
        11.5,
        0.23,
        f"GROUP 20  /  MSML 642    •    {time}",
        10,
        MUTED,
    )
    text(
        slide,
        12.13,
        7.10,
        0.55,
        0.26,
        str(len(deck.slides)),
        11,
        MUTED,
        True,
        PP_ALIGN.RIGHT,
    )
    slide.notes_slide.notes_text_frame.text = f"{time}\n{script.strip()}"
    return slide


def caption(slide, value, y=6.68):
    text(slide, 0.68, y, 12.0, 0.27, value, 11, MUTED)


def frame(video, second, name, crop=None):
    dest = FIG / f"{name}.png"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-y",
        "-ss",
        str(second),
        "-i",
        str(video),
    ]
    if crop:
        command.extend(["-vf", f"crop={crop}"])
    run([*command, "-frames:v", "1", str(dest)], check=True)
    return dest


def save_figure(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{extension}", dpi=210, facecolor=f"#{WHITE}")
    plt.close(fig)
    return FIG / f"{name}.png"


def training_figure(rows):
    """Aggregate trailing 50 complete training episodes at each step count."""
    window = 50
    steps = np.array([int(row["timesteps"]) for row in rows])[window - 1 :]
    returns = np.array([float(row["total_reward"]) for row in rows])
    success = np.array([row["success"] == "True" for row in rows], dtype=float)
    history = [json.loads(row["reward_terms"]) for row in rows]
    reward_terms = {
        k: np.array([terms.get(k, 0) for terms in history])
        for k in ("progress", "misalignment", "success")
    }

    def rolling(values):
        return np.convolve(values, np.ones(window) / window, "valid")

    means, rates = rolling(returns), 100 * rolling(success)
    progress, penalty, dock = (rolling(values) for values in reward_terms.values())
    write_rows(
        DATA / "quarter_arc_trailing_50.csv",
        [
            dict(
                timesteps=int(t),
                mean_episode_return=r,
                docking_percent=s,
                progress_reward=p,
                misalignment_reward=m,
                dock_bonus=d,
            )
            for t, r, s, p, m, d in zip(
                steps, means, rates, progress, penalty, dock, strict=True
            )
        ],
    )
    fig, ax = plt.subplots(1, 2, figsize=(11.75, 3.72), layout="constrained")
    for axis, series, label, color in (
        (ax[0], means, "Mean episode return", TEAL),
        (ax[1], rates, "Trailer docking rate (%)", RUST),
    ):
        axis.plot(steps / 1e6, series, color=f"#{color}", linewidth=2.6)
        axis.set_xlabel("Additional training steps (millions)")
        axis.set_title(label, loc="left", fontweight="bold", color=f"#{INK}")
        axis.set_xlim(0, 1.03)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.scatter(
            steps[[0, -1]] / 1e6,
            series[[0, -1]],
            facecolors=f"#{WHITE}",
            edgecolors=f"#{color}",
            linewidths=1.8,
            zorder=4,
        )
    ax[0].axhline(0, color=f"#{MUTED}", lw=0.8, alpha=0.65)
    ax[0].set_ylim(-100, 240)
    ax[1].set_ylim(0, 62)
    ax[0].text(
        0.06,
        216,
        f"First 50: {means[0]:.0f}   •   Last 50: {means[-1]:+.0f}",
        color=f"#{TEAL}",
        fontsize=11,
    )
    ax[1].text(
        0.06,
        57,
        f"First 50: {rates[0]:.0f}%   •   Last 50: {rates[-1]:.0f}%",
        color=f"#{RUST}",
        fontsize=11,
    )
    return save_figure(fig, "02_reverse_ppo_training")


def initial_training_figure(rows, *, zoom=False):
    """Plot the logged 30-degree run with a consistent rolling window."""
    last = 50
    source = [r for r in rows if int(r["timesteps"]) <= 2_000_000] if zoom else rows
    first_dock = next(r for r in source if r["success"] == "True")
    first_step = int(first_dock["timesteps"])
    steps = [int(r["timesteps"]) for r in source][last - 1 :]
    fields = (
        ("total_reward", "Mean episode return", TEAL),
        ("success", "Trailer docking rate (%)", RUST),
        ("path_mae_m", "Mean absolute cross-track error (m)", TEAL),
        ("trailer_heading_mae_deg", "Mean absolute trailer heading error (°)", TEAL),
    )
    rolling = {}
    for field, _, _ in fields:
        values = [
            100 * (r[field] == "True") if field == "success" else float(r[field])
            for r in source
        ]
        rolling[field] = np.convolve(values, np.ones(last) / last, "valid")
    write_rows(
        DATA
        / (
            "first_30deg_training_trailing_50.csv"
            if zoom
            else "full_30deg_training_trailing_50.csv"
        ),
        [
            {"timesteps": step, **{key: values[i] for key, values in rolling.items()}}
            for i, step in enumerate(steps)
        ],
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(11.75, 4.01), sharex=True, layout="constrained"
    )
    for axis, (field, title, tone) in zip(axes.flat, fields, strict=True):
        axis.plot(np.array(steps) / 1e6, rolling[field], color=f"#{tone}", lw=1.4)
        axis.axvline(first_step / 1e6, color=f"#{RUST}", ls="--", lw=1.1, alpha=0.75)
        axis.set_title(
            title, loc="left", fontweight="bold", color=f"#{INK}", fontsize=12
        )
        axis.set_xlim(0, 2.0 if zoom else 6.15)
        axis.set_xticks(np.arange(0, 2.01, 0.5) if zoom else np.arange(7))
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=10)
    for axis in axes[-1]:
        axis.set_xlabel("Additional training steps (millions)", fontsize=11)
    axes[0, 1].annotate(
        "First dock: 943k",
        xy=(first_step / 1e6, 2),
        xytext=(0.99, 0.82),
        textcoords=("data", "axes fraction"),
        color=f"#{RUST}",
        fontsize=10,
    )
    if not zoom:
        peak = int(np.argmax(rolling["success"]))
        peak_x, peak_y = steps[peak] / 1e6, rolling["success"][peak]
        axes[0, 1].scatter(peak_x, peak_y, s=20, color=f"#{RUST}", zorder=4)
        axes[0, 1].annotate(
            f"{peak_y:.0f}% at {peak_x:.2f}M",
            xy=(peak_x, peak_y),
            xytext=(4.28, 105),
            color=f"#{RUST}",
            fontsize=10,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": f"#{RUST}", "lw": 0.9},
        )
    axes[0, 1].set_ylim(-3, 117 if not zoom else 100)
    name = "02a_first_30deg_ppo_training" if zoom else "02a_full_30deg_ppo_training"
    return save_figure(fig, name)


def architecture():
    fig, ax = plt.subplots(figsize=(11.65, 2.1))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 12), ylim=(0, 2.3))
    ax.axis("off")
    for x, width, label, detail in (
        (0.03, 2.2, "Reference", "Known dock + route"),
        (2.55, 2.42, "State and preview", "Pose, hitch, path error"),
        (5.30, 2.65, "PPO or NMPC", "Bounded steering rate"),
        (8.28, 3.66, "Vehicle simulator", "2D Gymnasium / 3D MuJoCo"),
    ):
        ax.add_patch(
            plt.Rectangle((x, 0.75), width, 1.36, fc=f"#{PALE}", ec=f"#{LINE}")
        )
        ax.text(
            x + width / 2,
            1.62,
            label,
            ha="center",
            fontsize=15,
            weight="bold",
            color=f"#{TEAL}",
        )
        ax.text(x + width / 2, 1.12, detail, ha="center", fontsize=12, color=f"#{INK}")
    for a, b in ((2.24, 2.53), (4.98, 5.28), (7.96, 8.26)):
        ax.annotate(
            "",
            xy=(b, 1.42),
            xytext=(a, 1.42),
            arrowprops={"arrowstyle": "->", "color": f"#{MUTED}", "lw": 1.6},
        )
    ax.plot([10.3, 10.3, 3.75], [0.75, 0.34, 0.34], color=f"#{MUTED}", lw=1.2)
    ax.annotate(
        "",
        xy=(3.75, 0.75),
        xytext=(3.75, 0.34),
        arrowprops={"arrowstyle": "->", "color": f"#{MUTED}", "lw": 1.2},
    )
    ax.text(
        7.0,
        0.04,
        "Measured simulator state feeds back at the next step",
        ha="center",
        fontsize=11,
        color=f"#{MUTED}",
    )
    return save_figure(fig, "01_controller_pipeline")


def reward_figure(reward):
    """Plot the same Gaussian slices as the reward dashboard plus dock proximity."""
    w_tractor, w_trailer, w_lateral = reward["gaussian_tracking_weights"]
    lateral = np.linspace(-2, 2, 401)
    angle = np.linspace(-40, 40, 401)
    distance = np.linspace(0, 3, 301)
    radians = np.deg2rad(angle)
    fig, axes = plt.subplots(1, 3, figsize=(11.75, 3.20), layout="constrained")
    axes[0].plot(lateral, np.exp(-w_lateral * lateral**2), color=f"#{TEAL}", lw=2.3)
    axes[1].plot(
        angle,
        np.exp(-w_trailer * radians**2),
        color=f"#{TEAL}",
        lw=2.3,
        label="Trailer",
    )
    axes[1].plot(
        angle,
        np.exp(-(w_tractor + w_trailer) * radians**2),
        color=f"#{RUST}",
        ls="--",
        lw=1.7,
        label="Tractor + trailer",
    )
    axes[1].legend(loc="upper right", fontsize=9, frameon=False)
    radius = reward["dock_proximity_radius_m"]
    proximity = reward["dock_proximity"] * np.maximum(1 - distance / radius, 0)
    axes[2].plot(distance, proximity, color=f"#{RUST}", lw=2.3)
    for ax, (title, xlabel, ylabel) in zip(
        axes,
        (
            ("Lateral alignment", "Trailer tail error (m)", "Gaussian score G"),
            ("Heading alignment", "Heading error (°)", ""),
            ("Dock proximity", "Distance to dock (m)", "Potential (points)"),
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontweight="bold", color=f"#{INK}")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    for ax in axes[:2]:
        ax.set_ylim(-0.03, 1.1)
    return save_figure(fig, "01a_gaussian_reward_and_dock_proximity")


def reward_equations(reward):
    """Render the implemented 30-degree alignment-proximity reward."""
    progress = reward["progress"]
    penalty = reward["gaussian_alignment_penalty"]
    w_tractor, w_trailer, w_lateral = reward["gaussian_tracking_weights"]
    equation = (
        rf"$r_t={progress:g}\,[\min(\Delta s_t,0)+G_t\max(\Delta s_t,0)]"
        rf"-{penalty:.2f}(1-G_t)+\Delta\Phi_t+R_{{\mathrm{{events}},t}}$"
    )
    alignment = (
        rf"$G_t=\exp[-({w_tractor:g}\,e_{{\psi,\mathrm{{tractor}}}}^2"
        rf"+{w_trailer:.3f}\,e_{{\psi,\mathrm{{trailer}}}}^2"
        rf"+{w_lateral:g}\,e_y^2)]$"
    )
    fig = plt.figure(figsize=(11.30, 1.12))
    fig.text(0.02, 0.70, equation, color=f"#{INK}", fontsize=19, va="center")
    fig.text(0.02, 0.24, alignment, color=f"#{TEAL}", fontsize=16, va="center")
    return save_figure(fig, "01b_reverse_ppo_reward_equations")


def noise_figure(rows):
    """Plot recorded docking success under shared filtered measurement noise."""
    fig, ax = plt.subplots(figsize=(9.15, 3.50), layout="constrained")
    for method, tone in (("ppo", TEAL), ("nmpc", RUST)):
        selected = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["condition"][-1],
        )
        successes = [int(row["successes"]) for row in selected]
        ax.plot(
            range(1, 6), successes, "o-", lw=2.5, color=f"#{tone}", label=method.upper()
        )
        ax.annotate(
            str(successes[-1]),
            (5, successes[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=f"#{tone}",
        )
    ax.set_xticks(
        range(1, 6),
        [
            "0.02 m\n0.1°",
            "0.05 m\n0.25°",
            "0.10 m\n0.5°",
            "0.20 m\n1.0°",
            "0.40 m\n2.0°",
        ],
    )
    ax.set(
        xlim=(0.8, 5.35),
        ylim=(0, 108),
        ylabel="Docking successes out of 100",
        xlabel="Noise standard deviations: position / heading and articulation",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower left", frameon=False)
    return save_figure(fig, "06_gaussian_measurement_noise_results")


def comparison_figure(score):
    fig, axis = plt.subplots(figsize=(7, 3.3), layout="constrained")
    x = np.arange(2)
    for method, offset, color in (("ppo", -0.18, TEAL), ("nmpc", 0.18, RUST)):
        docks = [
            int(score[backend, method]["trailer_docks"]) for backend in ("2d", "3d")
        ]
        bars = axis.bar(
            x + offset, docks, 0.31, color=f"#{color}", label=method.upper()
        )
        axis.bar_label(
            bars,
            [f"{v}/10" for v in docks],
            padding=5,
            fontsize=13,
            fontweight="bold",
            color=f"#{INK}",
        )
    axis.set_xticks(x, ["2D Gymnasium", "3D MuJoCo"])
    axis.set_ylim(0, 12.5)
    axis.set_yticks(range(0, 11, 2))
    axis.set_ylabel("Trailer docks")
    axis.legend(loc="upper center", ncol=2, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, "03_matched_compact_docking")


def speed_figure(before, after):
    fig, axes = plt.subplots(1, 2, figsize=(11.75, 3.03), layout="constrained")
    for ax, title, values, limit, unit in (
        (
            axes[0],
            "Successful docks",
            [int(r["successes"]) for r in (before, after)],
            118,
            "/100",
        ),
        (
            axes[1],
            "Mean time among successful docks",
            [float(r["mean_time_s_successes"]) for r in (before, after)],
            88,
            " s",
        ),
    ):
        bars = ax.bar([0, 1], values, width=0.54, color=[f"#{MUTED}", f"#{TEAL}"])
        ax.bar_label(
            bars,
            [f"{v:g}{unit}" for v in values],
            fontsize=14,
            fontweight="bold",
            padding=4,
        )
        ax.set_xticks([0, 1], ["Fixed reverse", "Learned speed"])
        ax.set_ylim(0, limit)
        ax.set_title(title, loc="left", color=f"#{INK}", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, "04_speed_action_open_yard")


def obstacle_figure(frames):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.42), layout="constrained")
    for ax, path, title in zip(
        axes,
        frames,
        ("1  Pull forward", "2  Reverse around the obstacle", "3  Dock"),
        strict=True,
    ):
        ax.imshow(plt.imread(path))
        ax.set_title(title, loc="left", fontsize=14, color=f"#{INK}", fontweight="bold")
        ax.axis("off")
    return save_figure(fig, "05_obstacle_maneuver_sequence")


def build():
    for folder in (FIG, MEDIA, DATA):
        folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
    raw = archived(f"results/{TRAIN_ID}/metrics.csv")
    (DATA / "quarter_arc_training_episodes.csv").write_text(raw)
    training = training_figure(rows_from(raw))
    arc30_raw = archived(f"results/{ARC30_ID}/metrics.csv")
    write_rows(
        DATA / "first_30deg_training_episodes.csv",
        [
            {
                key: row[key]
                for key in (
                    "index",
                    "timesteps",
                    "success",
                    "total_reward",
                    "path_mae_m",
                    "trailer_heading_mae_deg",
                )
            }
            for row in rows_from(arc30_raw)
        ],
    )
    initial_training = initial_training_figure(rows_from(arc30_raw))
    initial_training_figure(rows_from(arc30_raw), zoom=True)
    full_chart = f"results/{ARC30_ID}/figures/through_6054249_steps/learning_curves.png"
    (FIG / "02a_30deg_archived_full_learning_curves.png").write_bytes(
        check_output(["git", "-C", str(SNAP), "show", f"{ARCHIVE}:{full_chart}"])
    )
    pipeline = architecture()
    reward = yaml.safe_load(archived(REWARD_CONFIG))["reward"]
    reward_graph = reward_figure(reward)
    reward_equation = reward_equations(reward)
    noise_rows = [
        row
        for row in rows_from((SNAP / "results" / NOISE_ID / "metrics.csv").read_text())
        if row["source"] == "noise_filtered" and row["method"] in ("ppo", "nmpc")
    ]
    write_rows(DATA / "gaussian_measurement_noise_filtered_results.csv", noise_rows)
    noise_graph = noise_figure(noise_rows)

    compare_raw = archived(f"results/{COMPARE_ID}/report_comparison_metrics.csv")
    (DATA / "compact_paired_comparison.csv").write_text(compare_raw)
    score = {(r["backend"], r["method"]): r for r in rows_from(compare_raw)}
    comparison = comparison_figure(score)
    feature = rows_from((SNAP / "results" / LADDER_ID / "metrics.csv").read_text())
    cells = {
        (r["condition"], r["rung"], r["method"]): r
        for r in feature
        if r["set"] == "test"
    }
    before, after = (cells["open", rung, "ppo"] for rung in ("b0r", "b1"))
    write_rows(DATA / "yard_feature_study_metrics.csv", list(cells.values()))
    speed = speed_figure(before, after)
    speed_results = json.loads(
        (ROOT / "results" / COMPACT_SPEED_ID / "summary.json").read_text()
    )
    straight, arc = (
        speed_results[route]["arms"]["signed_speed"]["seeds"]["0"]
        for route in ("straight", "arc30")
    )
    timeouts = sum(item["outcomes"].get("time_limit", 0) for item in (straight, arc))
    yard = json.loads((SNAP / "results" / YARD_ID / "summary.json").read_text())
    (DATA / "hard_layout_heldout_summary.json").write_text(
        json.dumps(yard, indent=2) + "\n"
    )

    replay = MEDIA / "compact_90deg_ppo_2d.mp4"
    shutil.copy2(REVERSE_CLIP, replay)
    shutil.copy2(OBSTACLE_CLIP, MEDIA / "blocked_yard_ppo_mujoco.mp4")
    poster = frame(replay, 0.3, "reverse_demo_poster")
    docked = frame(replay, 44.5, "reverse_demo_docked")
    overview = frame(replay, 2.0, "compact_route_overview", "375:355:1057:165")
    obstacle_frames = [
        frame(OBSTACLE_CLIP, t, name)
        for t, name in (
            (0.8, "yard_start"),
            (12.5, "yard_reverse"),
            (25.8, "yard_dock"),
        )
    ]
    obstacle = obstacle_figure(obstacle_frames)
    write_rows(
        DATA / "figure_sources.csv",
        [
            {"figure": figure, "source": source, "processing": processing}
            for figure, source, processing in (
                (
                    "01_controller_pipeline",
                    "Group20_ProposalPresentation.pptx (1).pdf, slide 2",
                    "Redrawn for the implemented reverse-only task",
                ),
                (
                    "01a_gaussian_reward_and_dock_proximity",
                    f"{ARCHIVE}:{REWARD_CONFIG}",
                    "Two alignment-score slices and the dock-proximity potential",
                ),
                (
                    "01b_reverse_ppo_reward_equations",
                    f"{ARCHIVE}:{REWARD_CONFIG}",
                    "Implemented 30-degree alignment-proximity reward",
                ),
                (
                    "06_gaussian_measurement_noise_results",
                    f"controller-worktree/results/{NOISE_ID}/metrics.csv",
                    "Recorded filtered-observation PPO and NMPC cases, 100 per level",
                ),
                (
                    "02a_full_30deg_ppo_training",
                    f"{ARCHIVE}:results/{ARC30_ID}/metrics.csv",
                    "Trailing 50 completed episodes over the full saved 6.05M steps",
                ),
                (
                    "02a_first_30deg_ppo_training",
                    f"{ARCHIVE}:results/{ARC30_ID}/metrics.csv",
                    "Trailing 50 completed episodes, zoomed to first two million steps",
                ),
                (
                    "02a_30deg_archived_full_learning_curves",
                    f"{ARCHIVE}:{full_chart}",
                    "Original six-panel training figure through 6.05 million steps",
                ),
                (
                    "02_reverse_ppo_training",
                    f"{ARCHIVE}:results/{TRAIN_ID}/metrics.csv",
                    "Arithmetic mean of the trailing 50 completed episodes",
                ),
                (
                    "03_matched_compact_docking",
                    f"{ARCHIVE}:results/{COMPARE_ID}/report_comparison_metrics.csv",
                    f"Trailer dock counts; paired NMPC source {NMPC_ID}",
                ),
                (
                    "04_speed_action_open_yard",
                    f"controller-worktree/results/{LADDER_ID}/metrics.csv",
                    "Open-yard test, PPO B0r vs B1; time conditional on docking",
                ),
                (
                    "Compact signed-speed held-out scores (editable slide text)",
                    f"results/{COMPACT_SPEED_ID}/summary.json",
                    "Final checkpoint from one seed, 100 held-out starts per route",
                ),
                (
                    COMPACT_SPEED_CURVES.stem,
                    f"results/{COMPACT_SPEED_ID}/training/mixed_signed_speed_seed0.csv",
                    "Archived six-panel figure, trailing up to 50 episodes per route",
                ),
                (
                    "05_obstacle_maneuver_sequence",
                    str(OBSTACLE_CLIP.relative_to(ROOT)),
                    "MuJoCo frames at playback times 0.8, 12.5 and 25.8 seconds",
                ),
                (
                    "compact_route_overview; reverse_demo_poster; reverse_demo_docked",
                    str(REVERSE_CLIP.relative_to(ROOT)),
                    "Frames cropped or extracted from replay",
                ),
            )
        ],
    )

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333333), Inches(7.5)
    deck.core_properties.title = "Trajectory-Aware Control for Tractor–Trailer Docking"
    deck.core_properties.author = "Nandan Prince and Chris Pedretti"

    s = page(
        deck,
        "Autonomous tractor–trailer reverse docking",
        "Task and goal",
        "0:00–1:05",
        """
We proposed that a PPO policy with path-relative inputs could reverse a
tractor and semitrailer into a dock, and that we would compare it with
model-based NMPC. We now have both running against the same simulated
task. The plot shows the reference that the trailer tail should follow.
The hard part is that the tractor steers while the trailer reacts through
the hitch. Success is a trailer within position and heading tolerance,
contained in the bay, with neither collision nor jackknife. The proposal's
90% nominal held-out target was a goal. The compact comparison in this
talk is a ten-case matched pilot and does not establish that target.
The talk follows the work in order: learn to reverse, benchmark the
same maneuver, then add forward and reverse speed control.
""",
    )
    text(s, 0.66, 1.58, 11.7, 0.36, "Nandan Prince & Chris Pedretti", 17, RUST, True)
    text(
        s,
        0.68,
        2.18,
        6.95,
        1.15,
        "Can PPO learn to reverse into a dock?\n"
        "How does it compare with NMPC\n"
        "on the same starts and paths?",
        22,
        INK,
        True,
    )
    box(s, 0.67, 3.95, 6.90, 1.99, PALE)
    text(s, 0.91, 4.19, 6.41, 0.30, "What counts as a dock", 18, TEAL, True)
    text(
        s,
        0.91,
        4.70,
        6.39,
        0.99,
        "Trailer pose within tolerance\n"
        "Trailer fully inside the bay\nNo collision or jackknife",
        18,
    )
    photo(s, overview, 7.86, 1.94, 4.65, 4.62)

    s = page(
        deck,
        "The shared reverse-only system",
        "Method and implementation",
        "1:05–1:55",
        """
Follow the pipeline from left to right. The known dock and fixed route
give the policy a tracking reference. The observation includes lateral
and heading errors, hitch angle, steering, and local preview points.
PPO learns to return a steering rate from the observation. NMPC predicts
the articulated motion over a short horizon, finds a steering sequence
that reduces tracking error, and applies the first command. Both run
with bounded steering rate and the same fixed low reverse speed. We
built the kinematic Gymnasium task and configured the MuJoCo rig, then
used a common command, feedback, and result interface to replay the same
scenario. That shared replay is how we make the controller comparison
meaningful. Planning and variable speed come later in the talk.
""",
    )
    photo(s, pipeline, 0.67, 1.62, 12.0, 2.35)
    for x, title, details in (
        (
            0.68,
            "What PPO learns",
            "A steering-rate command from path preview,\n"
            "heading error, articulation and steering.",
        ),
        (
            6.82,
            "What NMPC computes",
            "A steering sequence from a vehicle model;\n"
            "apply the first command and solve again.",
        ),
    ):
        box(s, x, 4.28, 5.83, 1.59, PALE)
        text(s, x + 0.18, 4.48, 5.45, 0.34, title, 19, TEAL, True)
        text(s, x + 0.18, 4.99, 5.46, 0.71, details, 15)
    text(
        s,
        0.68,
        6.20,
        11.9,
        0.42,
        "Matched interface: fixed −0.20 m/s reverse speed and bounded steering rate.",
        16,
        INK,
        True,
    )

    s = page(
        deck,
        "Reward shaping: align first, then finish the dock",
        "PPO reward design",
        "1:55–2:30",
        """
These are the reward shapes used in the curved reverse training. The
Gaussian score is highest when the trailer tail is on the path and both
headings are aligned. It scales positive path progress, so advancing
while drifting earns less. The dock proximity curve is a potential:
PPO earns its change, while a successful dock gives a separate one-time
bonus. The Gaussian here shapes the reward. Gaussian measurement noise
was a separate robustness experiment shown in the backup.
""",
    )
    text(
        s,
        0.68,
        1.52,
        12,
        0.36,
        "30° training: Gaussian alignment, dock proximity, and terminal rewards",
        17,
        MUTED,
    )
    photo(s, reward_graph, 0.67, 1.93, 12.0, 3.15)
    photo(s, reward_equation, 0.75, 5.12, 11.75, 1.18)
    caption(
        s,
        "Δs is progress toward the dock. ΔΦ is change in proximity. Docking adds +100.",
    )

    s = page(
        deck,
        "30° training: from zero docks to a 100% window",
        "Early PPO training",
        "2:30–3:15",
        """
Our first sustained 30-degree learning run illustrates why we tracked
error as well as the final outcome. It was a one-sided run initialized
from an earlier PPO checkpoint. There were 871 completed episodes
without a dock. By the last 50 before the first success, mean path
error had already fallen to about half a meter. Point to the dashed
line at 943,000 steps, where the first stochastic training dock
occurred. At 5.95M steps the trailing 50 training episodes all docked.
By the end of the saved log, that rate was back to 30%, so the peak
was real but short-lived. A separate mirrored 30-degree checkpoint
was used to start the 90-degree run on the next slide.
""",
    )
    text(
        s,
        0.68,
        1.50,
        12,
        0.39,
        "One-sided 30° approach  •  2D PPO  •  full 6.05M-step training log",
        16,
        MUTED,
    )
    photo(s, initial_training, 0.67, 1.96, 12.0, 4.00)
    box(s, 0.67, 6.04, 12.0, 0.47, PALE)
    text(
        s,
        0.83,
        6.13,
        11.67,
        0.29,
        "Before the first dock, mean path error fell from 3.11 m to 0.55 m.",
        15,
        TEAL,
        True,
    )
    caption(
        s,
        "Rolling 50 training episodes. Peak: 50/50 docks. Final window: 15/50.",
    )

    s = page(
        deck,
        "How PPO learned the 90° reverse approach",
        "Training evidence",
        "3:15–3:55",
        """
For the 90-degree arcs, we warm-started from a separate mirrored
30-degree checkpoint and trained about one million more 2D steps.
The reward combined progress along the reverse route, tracking
alignment, and terminal docking or failure. From the first to the
last 50 episodes, mean return went from minus 53 to plus 187,
and docks went from 9 to 24. The curves can move independently:
progress rose and alignment penalties shrank even when docking fell.
The separate deterministic validation was 20 of 40 docks. This is one
training seed; the next slide shows one successful replay.
""",
    )
    text(
        s,
        0.68,
        1.53,
        12.0,
        0.52,
        "30° warm start → mirrored 90° arcs  •  seed 0  •  ~1M additional 2D steps",
        17,
        MUTED,
    )
    photo(s, training, 0.66, 2.02, 12.02, 3.81)
    box(s, 0.67, 5.94, 12.02, 0.58, PALE)
    text(
        s,
        0.84,
        6.06,
        11.68,
        0.36,
        "First → last 50: progress +121 → +202  •  misalignment −131 → −66",
        16,
        TEAL,
        True,
    )
    caption(
        s,
        "Trailing 50 episodes. Separate deterministic validation: 20/40 docks.",
    )

    s = page(
        deck,
        "Demo: one steering-only 90° dock",
        "Reverse policy replay",
        "3:55–4:55",
        """
Start the embedded clip. It is the original-side validation start
200002 with the final checkpoint plotted on the previous slide.
On the left, watch the hitch angle as PPO tracks the arc and then
straightens the whole rig. On the right, the full-route view shows
the transition to the final straight. The video runs about 47 seconds
at 3x playback. This is a selected deterministic success, not a
success-rate estimate. If the video does not play, use the separate
MP4 in the media folder or the final backup slide.
""",
    )
    s.shapes.add_movie(
        str(replay),
        Inches(0.70),
        Inches(1.67),
        Inches(8.95),
        Inches(5.0344),
        poster_frame_image=str(poster),
        mime_type="video/mp4",
    )
    box(s, 9.89, 2.12, 2.71, 3.57, PALE)
    text(s, 10.08, 2.37, 2.30, 0.38, "Watch for", 19, TEAL, True)
    text(
        s,
        10.08,
        2.99,
        2.26,
        1.62,
        "Trailer tracking the arc\n\nRig straightening at the dock",
        17,
    )
    text(s, 10.08, 5.03, 2.27, 0.33, "About 47 s at 3×", 12, MUTED)

    s = page(
        deck,
        "NMPC docked more often on matched starts",
        "Compact comparison",
        "4:55–6:25",
        """
Now compare the full set of prescribed cases. The compact pilot replayed
ten matched cases per simulator: five reference types, each with one
nominal and one offset start. The references were straight, original and
mirrored 30 degrees, and original and mirrored 90 degrees. PPO and NMPC
had identical episode fingerprints. NMPC docked the trailer in ten out
of ten in 2D and in MuJoCo. The frozen PPO policy docked in seven in 2D
and six in MuJoCo. All PPO failures were workspace exits, including both
mirrored 90-degree cases in both simulators. These are trailer docks:
full-rig finishes are a stricter metric. Where both succeeded, mean
cross-track errors were similar, but that subset does not describe
failed runs. PPO's p95 online command latency was below 0.13 milliseconds
in both plants, versus around 4.7 milliseconds for NMPC. That is online
timing, not PPO training cost. This matrix is exploratory; it does not
estimate broad held-out robustness.
""",
    )
    text(
        s,
        0.67,
        1.52,
        12,
        0.43,
        "10 starts per simulator  •  straight, 30° and 90°  •  nominal and offset",
        16,
        MUTED,
    )
    photo(s, comparison, 0.66, 2.04, 7.52, 3.91)
    box(s, 8.42, 2.33, 4.25, 3.60, PALE)
    text(s, 8.64, 2.59, 3.75, 0.35, "What separated them", 18, TEAL, True)
    text(
        s,
        8.64,
        3.18,
        3.70,
        1.11,
        "PPO missed both mirrored 90° starts in both plants.",
        17,
    )
    text(
        s,
        8.64,
        4.56,
        3.70,
        1.11,
        "PPO was quicker per control call; NMPC docked more consistently.",
        16,
    )
    caption(
        s,
        "Matched feasibility pilot. One nominal and one offset start per route.",
    )

    s = page(
        deck,
        "Compact test: vary reverse speed",
        "Action-space extension",
        "6:25–7:08",
        """
The original compact PPO controlled steering rate at one fixed reverse
speed. Our first speed test also allowed forward motion. Every timeout
included forward motion, while every successful trial stayed in reverse.
That association motivated a narrower test. We now map the second
output to the reverse-to-stop range and keep the compact reward,
observations and routes from the signed-speed run. The reverse-only
training is pending. Next is the completed full-size yard experiment,
which uses a redesigned reward.
""",
    )
    text(
        s,
        0.68,
        1.57,
        12.0,
        0.34,
        "Compact 2D • straight and mirrored 30° • one policy • training pending",
        16,
        MUTED,
    )
    modes = (
        ("Fixed reverse", "[steering rate]", "Target speed fixed at −0.20 m/s"),
        (
            "Variable reverse speed",
            "[steering rate, target speed]",
            "Target speed from −0.20 m/s to a stop",
        ),
    )
    for i, (label, outputs, speed_range) in enumerate(modes):
        x = 0.68 + 6.10 * i
        box(s, x, 2.10, 5.88, 1.37, PALE)
        text(s, x + 0.16, 2.22, 5.53, 0.28, label, 15, TEAL, True)
        text(s, x + 0.16, 2.56, 5.53, 0.37, outputs, 21, INK, True)
        text(s, x + 0.16, 3.06, 5.53, 0.27, speed_range, 14, MUTED)
    text(
        s,
        0.69,
        3.72,
        11.9,
        0.32,
        "Steering rate: ±0.30 rad/s in both modes • commands every 0.10 s",
        15,
        MUTED,
    )
    box(s, 0.68, 4.27, 11.98, 1.18, WARM)
    text(s, 0.85, 4.43, 11.55, 0.34, "Why restrict the speed range?", 17, RUST, True)
    text(
        s,
        0.85,
        4.88,
        11.55,
        0.36,
        f"In the signed-speed pilot, all {timeouts} timeouts included forward motion.",
        16,
        INK,
    )
    text(
        s,
        0.69,
        5.72,
        11.95,
        0.46,
        "Next: a full-size yard with a redesigned reward and variable speed.",
        17,
        INK,
        True,
    )
    caption(s, "Reverse-only test keeps the signed-speed pilot's reward and starts.")

    s = page(
        deck,
        "Full-size yard: redesigned reward and variable speed",
        "Separate full-size yard study",
        "7:08–7:40",
        """
We moved to a full-size yard with a redesigned reward. Compare the selected
B0r and B1 runs, both with that reward and the predefined entry path.
Across the same 100 open-yard episodes, fixed reverse docked in 100 and
the speed-enabled policy in 98. Among successful episodes, mean time
fell from 73.09 to 37.22 seconds, about 49 percent. The next step adds
planned routes and obstacles, where a forward pull-up can set up the
reverse approach.
""",
    )
    box(s, 0.67, 1.62, 12.0, 0.73, PALE)
    text(
        s,
        0.88,
        1.80,
        11.48,
        0.36,
        "B0r fixed reverse vs. B1 signed speed • same redesigned yard reward",
        18,
        TEAL,
        True,
    )
    photo(s, speed, 0.66, 2.49, 12.05, 3.20)
    text(
        s,
        0.69,
        5.93,
        11.88,
        0.43,
        "About 49% less time among successes. Docking success was 100/100 vs. 98/100.",
        17,
        INK,
        True,
    )
    caption(
        s,
        "Full-size 2D open yard. Same reward and entry path, 100 matched starts.",
    )

    s = page(
        deck,
        "Obstacle extension: plan the way around",
        "Beyond the open yard",
        "7:40–8:32",
        """
Now consider what changes when the direct route is blocked. Hybrid
A* can supply a forward pull-up and a reverse leg around an
obstacle. These are frames from one selected MuJoCo demonstration.
The obstacle study asked a different question from the compact pilot.
In a separate held-out 2D maneuver test across 12 new hard layouts,
the selected PPO model docked 93 times out of 100 and NMPC docked 92.
Only five paired episodes disagreed, so that is similar performance for
the selected policy, not evidence of superiority. Other PPO training
seeds scored 86 and 87, showing that training reliability still matters.
The demo layout and checkpoint differ from the quantitative test.
""",
    )
    photo(s, obstacle, 0.66, 1.72, 12.0, 3.47)
    caption(
        s,
        "Frames from a selected MuJoCo demonstration, separate from the test set.",
        y=5.18,
    )
    box(s, 0.67, 5.62, 12.0, 0.77, PALE)
    text(
        s,
        0.87,
        5.80,
        11.60,
        0.49,
        "Separate held-out 2D hard-yard test: selected PPO 93/100, NMPC 92/100.",
        18,
        TEAL,
        True,
    )
    caption(
        s,
        "100 matched episodes across 12 new layouts. Other PPO seeds scored 86 and 87.",
    )

    s = page(
        deck,
        "What we learned",
        "Takeaways",
        "8:32–9:00",
        """
Reward improved before docking stabilized. NMPC docked more reliably on
the matched compact starts. Restricting the compact action to reverse
speed is the next test. In the full-size yard, the signed-speed policy
completed its successful maneuvers faster. A planned route gave the
vehicle a pull-up around the obstacle. Hand over for Q&A and transition.
""",
    )
    for i, (heading, detail) in enumerate(
        (
            (
                "Reward improved before docking stabilized",
                "Show both curves when judging a policy.",
            ),
            (
                "NMPC handled the compact pilot more consistently",
                "Mirrored 90° starts exposed a weakness in PPO.",
            ),
            (
                "Speed control and route planning addressed different tasks",
                "Yard docks were faster among successes. Routes avoided obstacles.",
            ),
        )
    ):
        y = 1.88 + 1.43 * i
        box(s, 0.67, y, 12.0, 1.15, PALE)
        text(s, 0.88, y + 0.16, 11.54, 0.37, heading, 21, TEAL, True)
        text(s, 0.88, y + 0.65, 11.54, 0.35, detail, 16)

    s = page(
        deck,
        "Reward breakdown and matched metrics",
        "Q&A backup",
        "Backup",
        """
Training components are averages of the first and last 50 completed
quarter-arc training episodes; some reward terms are omitted here.
Comparison latency pools all controller calls. The cross-track and
time summaries in the source CSV use only shared successful cases.
""",
    )
    for x, heading, content in (
        (
            0.69,
            "Mean reward component: first → last 50",
            "Progress: +121 → +202\n"
            "Misalignment: −131 → −66\nTerminal docking bonus: +18 → +48",
        ),
        (
            6.90,
            "p95 online controller latency",
            "2D: PPO 0.092 ms / NMPC 4.666 ms\n"
            "3D: PPO 0.125 ms / NMPC 4.788 ms\nNo control deadline misses in either.",
        ),
    ):
        box(s, x, 2.10, 5.67, 2.68, PALE)
        text(s, x + 0.17, 2.34, 5.33, 0.65, heading, 17, TEAL, True)
        text(s, x + 0.17, 3.22, 5.33, 1.39, content, 15)
    caption(
        s,
        "Rounded component values. Online latency excludes PPO training expense.",
    )

    s = page(
        deck,
        "Implemented curved reverse reward",
        "Q&A backup",
        "Backup",
        """
The equation on top is the 30-degree alignment-proximity configuration.
All heading errors in G use radians, and lateral error uses meters.
Delta s is previous remaining path distance minus current remaining path
distance. For an unsuccessful terminal step, current potential is zero so
previously accrued shaping is removed from the undiscounted return. The
event rewards are applied as indicators. The later full-rig configuration
adds its own alignment-potential change and completion bonus, in addition
to the +100 trailer dock reward.
""",
    )
    photo(s, reward_equation, 0.72, 1.59, 11.92, 1.35)
    for y, head, detail in (
        (
            3.10,
            "Proximity potential",
            "Φ(d) = 30 max(0, 1 − d / 2 m). "
            "On failure, the final potential is set to zero.",
        ),
        (
            4.18,
            "Terminal outcomes",
            "+100 dock, −100 collision, −100 jackknife, −50 workspace exit.",
        ),
        (
            5.26,
            "Later full-rig configuration",
            "Adds the change in rig-alignment "
            "potential and a +25 bonus for full-rig docking.",
        ),
    ):
        box(s, 0.69, y, 11.95, 0.91, PALE)
        text(s, 0.86, y + 0.13, 11.57, 0.28, head, 16, TEAL, True)
        text(s, 0.86, y + 0.47, 11.57, 0.31, detail, 14)
    caption(
        s,
        "In G, heading errors are in radians. All distances are in meters.",
    )

    s = page(
        deck,
        "90° reverse demo stills",
        "Q&A backup",
        "Backup",
        "Demo fallback. Same deterministic seed and checkpoint in both frames.",
    )
    photo(s, poster, 0.68, 1.83, 5.86, 3.31)
    photo(s, docked, 6.80, 1.83, 5.86, 3.31)
    text(
        s, 0.70, 5.36, 5.82, 0.38, "Start: reverse down the quarter arc", 17, TEAL, True
    )
    text(s, 6.82, 5.36, 5.82, 0.38, "Finish: aligned in the bay", 17, TEAL, True)
    caption(s, "2D render from the original-side validation seed 200002.")

    s = page(
        deck,
        "Gaussian noise was a separate robustness test",
        "Q&A backup",
        "Backup",
        """
This is the full-size 2D maneuver variant, not the compact reverse-only
training run. Zero-mean Gaussian noise perturbs the measured tractor
position, heading and articulation. Both controllers receive the state
after the same fixed-gain observer. Task outcomes use simulator ground
truth. The noise levels jointly vary position and angle uncertainty.
The observer was tuned on a separate pilot; the higher noise levels
are stress tests. The curves show only the recorded filtered runs.
""",
    )
    text(
        s,
        0.67,
        1.53,
        12,
        0.41,
        "2D yard variant • shared fixed-gain observer • 100 trials per setting",
        16,
        MUTED,
    )
    photo(s, noise_graph, 0.68, 2.02, 12.0, 4.15)
    caption(s, "Zero-mean noise affects measured position, heading and hitch angle.")

    s = page(
        deck,
        "Compact signed-speed training curves",
        "Q&A backup",
        "Backup",
        """
The two curves describe route families within one jointly trained policy.
Rolling training scores improved late, but deterministic evaluation of
the final checkpoint timed out on all 30-degree starts. The forward
distance plot is cumulative within each episode. The evaluation CSV
records many short forward segments on the timed-out cases.
""",
    )
    text(
        s,
        0.68,
        1.53,
        12,
        0.33,
        "Straight and two-sided 30° starts • trailing 50 training episodes per route",
        16,
        MUTED,
    )
    photo(s, COMPACT_SPEED_CURVES, 0.68, 1.96, 12.0, 4.43)
    caption(
        s,
        f"Held-out docks: {straight['docks']}/{straight['episodes']} straight; "
        f"{arc['docks']}/{arc['episodes']} on the 30° arc. One training seed.",
    )
    deck.save(OUT / "Autonomous Trailer Docking - Compact Study.pptx")


if __name__ == "__main__":
    build()
