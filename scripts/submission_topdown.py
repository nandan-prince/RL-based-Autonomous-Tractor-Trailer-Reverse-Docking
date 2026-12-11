"""Render the Gymnasium submission videos from recorded simulator states."""

from math import hypot
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from trailer_docking.core.geometry import Bounds1D
from trailer_docking.core.state import Point2D, VehicleState
from trailer_docking.evaluation.video import MP4Recorder
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.visualization.topdown import TopDownView


def record_topdown(
    path: Path,
    env: ScenarioDockingEnv,
    states: list[VehicleState],
    route: tuple[Point2D, ...],
    title: str,
    subtitle: str,
    outcome: str,
    playback: int,
) -> None:
    built = env.built
    vehicle, dock = built.vehicle, built.dock
    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    grid = fig.add_gridspec(1, 2, width_ratios=(2.65, 1), wspace=0.24)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.13, top=0.82)
    close = TopDownView(
        vehicle, dock, title="Tractor-trailer close-up", axes=fig.add_subplot(grid[0])
    )
    overview = TopDownView(
        vehicle, dock, title="Full route", axes=fig.add_subplot(grid[1])
    )
    fig.text(0.07, 0.94, title, fontsize=19, fontweight="bold", color="#142130")
    fig.text(0.07, 0.89, subtitle, fontsize=11, color="#455465")
    status = fig.text(0.07, 0.045, "", fontsize=11, color="#142130")
    for view in (close, overview):
        view.set_route(route)
        view.set_obstacles(built.obstacles)

    points = [*route, dock.geometry.target_position]
    for state in states:
        points.extend((state.tractor_pose.position, state.trailer_pose.position))
    span = vehicle.trailer.hitch_to_axle + vehicle.tractor.footprint_x.maximum
    margin = max(2.5, span * 0.65)
    x_bound = Bounds1D(
        min(p.x for p in points) - margin, max(p.x for p in points) + margin
    )
    y_bound = Bounds1D(
        min(p.y for p in points) - margin, max(p.y for p in points) + margin
    )
    overview.set_view_bounds(x_bound, y_bound)
    close.set_view_bounds(x_bound, y_bound)
    step = 10
    fps = playback / (step * vehicle.timing.controller_period)
    target = dock.geometry.target_position
    with MP4Recorder(path, fps=fps) as recorder:
        indices = sorted({*range(0, len(states), step), len(states) - 1})
        for index in indices:
            state = states[index]
            close.update(state)
            overview.update(state)
            tractor = state.tractor_pose
            trailer = state.trailer_pose
            x, y = close.display_xy(
                Point2D((tractor.x + trailer.x) / 2, (tractor.y + trailer.y) / 2)
            )
            close.axes.set_xlim(x - span, x + span)
            close.axes.set_ylim(y - 0.72 * span, y + 0.72 * span)
            tail = vehicle.trailer.rear_face(trailer)
            phase = (
                outcome
                if index == len(states) - 1
                else "Forward"
                if state.longitudinal_speed > 0.01
                else "Reversing"
                if state.longitudinal_speed < -0.01
                else "Stationary"
            )
            status.set_text(
                f"{phase}    •    Time {state.simulation_time:.1f} s    •    "
                f"Tail to target {hypot(tail.x - target.x, tail.y - target.y):.2f} m"
            )
            canvas.draw()
            recorder.append(np.asarray(canvas.buffer_rgba())[:, :, :3])
        recorder.hold_last(2.0)
