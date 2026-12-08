"""Tkinter control window: edit a scenario, train, and run docking tests.

Run from the repository root::

    python -m trailer_docking.ui.app

The left column holds three tabs (``Scenario``, ``Training``, ``Docking
test``); the right side shows the live top-down view of whichever of training
or testing is running.  This module is only the view: every decision is made
by :class:`~trailer_docking.ui.controller.AppController`, which the window
polls about fifteen times a second.

``--smoke-test SECONDS`` opens the window, closes it again after that many
seconds, and exits with status 0; it exists for automated verification.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import tkinter as tk
from collections.abc import Callable, Sequence
from math import degrees, isfinite, radians
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Any

from trailer_docking.core.config import ConfigurationError
from trailer_docking.core.obstacles import Obstacle
from trailer_docking.core.state import VehicleState
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.ui.controller import (
    BACKENDS,
    CONTROL_HELP,
    GROUPS,
    PARAMETER_HELP,
    PARAMETERS,
    PHYSICS_GROUP,
    PHYSICS_GROUP_NOTE,
    AppController,
    ControllerError,
    ParameterSpec,
    format_obstacles,
    parse_obstacles,
    shipped_bundles,
)
from trailer_docking.ui.presets import (
    MODEL_DIRECTORY,
    PRESET_DIRECTORY,
    ObstacleLayout,
    Preset,
    PresetError,
    last_session_path,
    list_presets,
    load_last_session,
    load_obstacle_layouts,
    load_preset,
    save_last_session,
    save_preset,
)
from trailer_docking.ui.theme import (
    DEFAULT_MODE,
    LIGHT,
    MODES,
    Palette,
    apply_theme,
    other_mode,
    style_canvas,
    style_figure,
    style_listbox,
)

REFRESH_MILLISECONDS = 66  # about 15 Hz


def _same_file(first: str | Path, second: str | Path) -> bool:
    """Whether two paths name the same file, however they are written."""

    return Path(first).resolve() == Path(second).resolve()


POLICY_LATEST, POLICY_BASELINE, POLICY_FILE = "latest", "baseline", "file"
POLICY_BUNDLE, POLICY_NMPC, POLICY_LQR = "bundle", "nmpc", "lqr"
BUNDLE_FILETYPES = (
    ("Policy bundle", "*.dockpolicy.zip"),
    ("All files", "*.*"),
)
SCENARIO_FILETYPES = (("Scenario YAML", "*.yaml *.yml"), ("All files", "*.*"))
POLICY_FILETYPES = (("Saved policy", "*.zip"), ("All files", "*.*"))

PPO_FIELDS = (
    ("learning_rate", "Learning rate", "0.0003"),
    ("n_steps", "Rollout steps", "1024"),
    ("batch_size", "Batch size", "256"),
    ("n_epochs", "Epochs per rollout", "10"),
    ("gamma", "Discount (gamma)", "0.99"),
    ("gae_lambda", "GAE lambda", "0.95"),
    ("clip_range", "Policy clip range", "0.2"),
    ("clip_range_vf", "Value clip range (blank = off)", ""),
    ("entropy_coefficient", "Entropy coefficient", "0.0"),
    ("value_coefficient", "Value-loss coefficient", "0.5"),
    ("max_grad_norm", "Maximum gradient norm", "0.5"),
    ("target_kl", "Target KL (blank = off)", ""),
)

TRAINING_REWARD_KEYS = (
    "path_lateral_weight",
    "path_heading_weight",
    "reward_progress",
    "reward_time",
    "reward_lateral_improvement",
    "reward_lateral_deviation_multiplier",
    "reward_heading_improvement",
    "reward_articulation",
    "reward_steering_rate",
    "reward_success",
    "reward_collision",
    "reward_jackknife",
    "reward_out_of_bounds",
)
GAUSSIAN_REWARD_KEYS = (
    "reward_progress",
    "reward_success",
    "reward_collision",
    "reward_jackknife",
    "reward_out_of_bounds",
)


TOOLTIP_DELAY_MILLISECONDS = 450
# Help for controls that are not scenario parameters, found by their caption.
CAPTION_HELP = {
    "Algorithm": "method",
    "Simulator": "training_backend",
    "Number of runs": "runs",
    "Timesteps per run": "timesteps",
    "Experiment name": "purpose",
    "Timesteps": "timesteps",
    "Training seed": "training_seed",
    "Independent runs": "runs",
    "Episode step limit": "max_episode_steps",
    "Save every N steps": "checkpoint_interval",
    "Device": "device",
    "Evaluate after training": "evaluation_episodes",
    "Learning rate": "learning_rate",
    "Rollout steps": "n_steps",
    "Batch size": "batch_size",
    "Epochs per rollout": "n_epochs",
    "Discount (gamma)": "gamma",
    "GAE lambda": "gae_lambda",
    "Policy clip range": "clip_range",
    "Value clip range (blank = off)": "clip_range_vf",
    "Entropy coefficient": "entropy_coefficient",
    "Value-loss coefficient": "value_coefficient",
    "Maximum gradient norm": "max_grad_norm",
    "Target KL (blank = off)": "target_kl",
    "Start training": "start",
    "Save portable model\N{HORIZONTAL ELLIPSIS}": "export",
    "Controller": "evaluation_controller",
    "Refresh": "refresh_models",
    "Open checkpoint\N{HORIZONTAL ELLIPSIS}": "policy_file",
    "Open portable model\N{HORIZONTAL ELLIPSIS}": "load_result",
    "Render live MuJoCo frames (slow)": "render_3d",
    "Render live MuJoCo frames": "render_3d",
    "Seed of first run": "training_seed",
    "Test episodes per run": "evaluation_episodes",
    "Test each run in:": "evaluation_episodes",
    "2D": "evaluate_2d",
    "3D": "evaluate_3d",
    "Start": "start",
    "Stop": "stop",
    "Export result\N{HORIZONTAL ELLIPSIS}": "export",
    "Episodes": "episodes",
    "Seed": "test_seed",
    "Latest training checkpoint": "policy_latest",
    "Loaded result bundle": "policy_bundle",
    "Untrained straight-reverse baseline": "policy_baseline",
    "NMPC controller": "policy_nmpc",
    "Saved policy file (.zip):": "policy_file",
    "Browse\N{HORIZONTAL ELLIPSIS}": "policy_file",
    "Run test": "run_test",
    "Load result\N{HORIZONTAL ELLIPSIS}": "load_result",
    "Show planned route": "show_route",
    "Render 3D runs (slower training)": "render_3d",
    "Apply": "apply",
    "Save scenario\N{HORIZONTAL ELLIPSIS}": "save_scenario",
    "Load scenario\N{HORIZONTAL ELLIPSIS}": "load_scenario",
    "Click the map to place": "obstacle_place",
    "Add at x, y": "obstacle_add",
    "Remove selected": "obstacle_remove",
    "Clear all": "obstacle_clear",
    "Length": "obstacle_size",
    "Width": "obstacle_size",
    "Height": "obstacle_size",
    "Turn (deg)": "obstacle_size",
    "x": "obstacle_add",
    "y": "obstacle_add",
}


class Tooltip:
    """A small help window shown while the pointer rests on a widget."""

    colors: Palette = LIGHT
    """Palette of the window; the application sets it when the theme changes."""

    def __init__(self, widget: tk.Misc, text: str) -> None:
        self.widget = widget
        self.text = text
        self._after: str | None = None
        self._window: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: object = None) -> None:
        self._cancel()
        self._after = self.widget.after(TOOLTIP_DELAY_MILLISECONDS, self._show)

    def _cancel(self) -> None:
        if self._after is not None:
            self.widget.after_cancel(self._after)
            self._after = None

    def _show(self) -> None:
        self._after = None
        if self._window is not None:
            return
        window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        window.wm_geometry(
            f"+{self.widget.winfo_rootx() + 16}"
            f"+{self.widget.winfo_rooty() + self.widget.winfo_height() + 4}"
        )
        tk.Label(
            window,
            text=self.text,
            justify=tk.LEFT,
            wraplength=320,
            background=Tooltip.colors.tooltip,
            foreground=Tooltip.colors.tooltip_text,
            relief=tk.FLAT,
            borderwidth=0,
            padx=10,
            pady=6,
        ).pack()
        self._window = window

    def _hide(self, _event: object = None) -> None:
        self._cancel()
        if self._window is not None:
            self._window.destroy()
            self._window = None


def help_for_caption(caption: str) -> str | None:
    """Help text for a control with this caption, if it has any."""

    for spec in PARAMETERS:
        if spec.label == caption:
            return PARAMETER_HELP.get(spec.key)
    key = CAPTION_HELP.get(caption)
    return None if key is None else CONTROL_HELP.get(key)


def attach_tooltips(widget: tk.Misc) -> int:
    """Give every captioned control under *widget* its help text.

    A caption's help also covers the entry or list on the same grid row, so
    the pointer can rest on either.  Returns how many tooltips were made.
    """

    made = 0
    for child in widget.winfo_children():
        made += attach_tooltips(child)
        try:
            caption = str(child.cget("text"))
        except tk.TclError:
            continue
        text = help_for_caption(caption)
        if text is None:
            continue
        Tooltip(child, text)
        made += 1
        info = child.grid_info()
        if not info:
            continue
        for sibling in widget.grid_slaves(row=int(info["row"])):
            if sibling is not child and not isinstance(sibling, ttk.Label):
                Tooltip(sibling, text)
                made += 1
    return made


def _whole_number(text: str, label: str, *, minimum: int) -> int:
    try:
        value = int(text.strip().replace("_", ""))
    except ValueError:
        raise ControllerError(f"{label}: '{text}' is not a whole number") from None
    if value < minimum:
        raise ControllerError(f"{label} must be at least {minimum}")
    return value


def _number(text: str, label: str, *, minimum: float | None = None) -> float:
    try:
        value = float(text.strip())
    except ValueError:
        raise ControllerError(f"{label}: '{text}' is not a number") from None
    if minimum is not None and value < minimum:
        raise ControllerError(f"{label} must be at least {minimum:g}")
    return value


def _optional_number(
    text: str, label: str, *, minimum: float | None = None
) -> float | None:
    return None if not text.strip() else _number(text, label, minimum=minimum)


class DockingApp:
    """The main window; a thin view over an :class:`AppController`."""

    def __init__(
        self,
        root: tk.Tk,
        controller: AppController,
        *,
        timesteps: int = 200_000,
        learning_rate: float | None = None,
        purpose: str = "ppo-ui",
        theme: str = DEFAULT_MODE,
        preset_directory: Path = PRESET_DIRECTORY,
        session_file: Path | None = None,
        restore_session: bool = True,
    ) -> None:
        self.root = root
        self.controller = controller
        # Where named presets are kept, and the file the form is written to on
        # close and restored from at start (None: no automatic persistence).
        self._preset_directory = Path(preset_directory)
        self._session_file = session_file
        self._preset_paths: dict[str, Path] = {}
        self._layouts: dict[str, ObstacleLayout] = {}
        self._colors = apply_theme(root, theme)
        Tooltip.colors = self._colors
        self._closed = False
        self._after_id: str | None = None
        self._view: Any = None
        self._canvas: Any = None
        self._shown_state: VehicleState | None = None
        self._shown_route: object = ()
        self._idle_obstacles: tuple[Any, ...] = ()
        self._trail_route: object = None
        self._shown_obstacles: object = ()
        # File of the model last chosen in the model list or a dialog, so a
        # refresh can keep it selected without choosing again.
        self._chosen_model: Path | None = None
        self._idle_route: tuple[Any, ...] = ()
        self._shown_frame: object = None
        self._photo: Any = None
        self._raw_3d_frame: Any = None
        self._rendered_3d_size: tuple[int, int] | None = None
        self._resize_3d_after_id: str | None = None
        self._shown_results: tuple[str, ...] = ()
        self._shown_training_status = ""
        self._parameter_vars: dict[str, tk.StringVar] = {}
        self._saved_policy_paths: dict[str, Path] = {}
        self._status_shows_activity = False
        self._shipped_bundle_paths: dict[str, Path] = {}
        self._last_model_refresh_checkpoint: str | None = None

        root.title("Tractor-trailer docking \N{EM DASH} training control")
        window_width = min(1400, max(root.winfo_screenwidth() - 80, 900))
        window_height = min(850, max(root.winfo_screenheight() - 120, 620))
        root.geometry(f"{window_width}x{window_height}")
        root.minsize(min(1100, window_width), min(620, window_height))
        root.protocol("WM_DELETE_WINDOW", self.close)

        self._build_header(root)
        ttk.Separator(root, orient=tk.HORIZONTAL).pack(fill=tk.X)
        panes = ttk.Frame(root, padding=(12, 10, 12, 0))
        panes.pack(fill=tk.BOTH, expand=True)
        notebook = ttk.Notebook(panes)
        notebook.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(panes)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        self._build_scenario_tab(notebook)
        self._build_training_tab(
            notebook, timesteps=timesteps, learning_rate=learning_rate, purpose=purpose
        )
        self._build_test_tab(notebook)
        # Scenario construction initializes variables shared by the training
        # reward editor, but the user-facing order follows the three normal
        # tasks: train, inspect/evaluate models, then advanced scene editing.
        notebook.insert(0, self._training_tab)
        notebook.insert(1, self._test_tab)
        notebook.select(self._training_tab)

        self._status_bar = tk.StringVar(value="Ready")
        ttk.Label(
            root, textvariable=self._status_bar, style="Status.TLabel", anchor=tk.W
        ).pack(side=tk.BOTTOM, fill=tk.X, before=panes)
        ttk.Separator(root, orient=tk.HORIZONTAL).pack(
            side=tk.BOTTOM, fill=tk.X, before=panes
        )
        self._displays = ttk.Notebook(right)
        self._displays.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 10))
        self._view_frame = ttk.Frame(self._displays)
        self._displays.add(self._view_frame, text="Top-down (2D and 3D runs)")
        self._frame_3d = ttk.Frame(self._displays)
        self._displays.add(self._frame_3d, text="3D view (MuJoCo)")
        from trailer_docking.ui.metrics_view import TrainingMetricsView

        self._metrics_frame = ttk.Frame(self._displays)
        self._displays.add(self._metrics_frame, text="Training metrics")
        self._metrics_view = TrainingMetricsView(self._metrics_frame)
        self._image_3d = ttk.Label(
            self._frame_3d,
            anchor=tk.CENTER,
            text="Select this tab to preview the scene in 3D.\n"
            "Runs on the 3D simulator are shown here while they run.",
        )
        self._image_3d.pack(fill=tk.BOTH, expand=True)
        self._frame_3d.bind("<Configure>", self._on_3d_panel_resized)
        self._displays.bind("<<NotebookTabChanged>>", self._on_display_changed)

        self._rebuild_view()
        self._refresh_presets()
        if restore_session:
            self._restore_session()
        self.tooltips = attach_tooltips(root)
        self._tick()

    # -------------------------------------------------------------- header

    def _build_header(self, root: tk.Tk) -> None:
        """Title, what is loaded, what the application is doing, and display
        switches that apply to the whole window."""

        header = ttk.Frame(root, style="Header.TFrame", padding=(16, 10))
        header.pack(side=tk.TOP, fill=tk.X)
        titles = ttk.Frame(header, style="Header.TFrame")
        titles.pack(side=tk.LEFT)
        ttk.Label(titles, text="Tractor-trailer docking", style="Title.TLabel").pack(
            anchor=tk.W
        )
        self._subtitle = tk.StringVar()
        ttk.Label(titles, textvariable=self._subtitle, style="Subtitle.TLabel").pack(
            anchor=tk.W
        )
        self._theme_button = ttk.Button(
            header, style="Ghost.TButton", command=self._on_toggle_theme
        )
        self._theme_button.pack(side=tk.RIGHT)
        self._show_route = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            header,
            text="Show planned route",
            style="Card.TCheckbutton",
            variable=self._show_route,
            command=self._on_route_toggled,
        ).pack(side=tk.RIGHT, padx=(0, 12))
        self._activity = tk.StringVar(value="Idle")
        self._activity_pill = ttk.Label(
            header, textvariable=self._activity, style="Idle.Pill.TLabel"
        )
        self._activity_pill.pack(side=tk.RIGHT, padx=(0, 16))
        self._refresh_header()

    def _refresh_header(self) -> None:
        built = self.controller.built
        boxes = len(built.obstacles)
        layouts = len(self.controller.scenario.obstacle_layouts)
        obstacles = (
            f"{layouts} obstacle layouts (one per episode)"
            if layouts
            else f"{boxes} obstacle{'' if boxes == 1 else 's'}"
        )
        self._subtitle.set(
            f"{built.vehicle.specification_id} \N{MIDDLE DOT} "
            f"{built.vehicle.trailer.variant} trailer \N{MIDDLE DOT} "
            f"{self.controller.scenario.planner} planner \N{MIDDLE DOT} "
            f"{obstacles}"
        )
        self._theme_button.configure(
            text=f"{other_mode(self._colors.mode).capitalize()} theme"
        )

    def _set_activity(self, text: str, kind: str) -> None:
        """Show what the application is doing in the header pill."""

        if self._activity.get() != text:
            self._activity.set(text)
        style = f"{kind}.Pill.TLabel"
        if str(self._activity_pill.cget("style")) != style:
            self._activity_pill.configure(style=style)

    def _on_toggle_theme(self) -> None:
        self.set_theme(other_mode(self._colors.mode))

    def set_theme(self, mode: str) -> None:
        """Switch between the light and dark look without losing any input."""

        self._colors = apply_theme(self.root, mode)
        Tooltip.colors = self._colors
        style_canvas(self._scenario_canvas, self._colors)
        for listbox in (self._obstacle_list, self._results):
            style_listbox(listbox, self._colors)
        if self._view is not None:
            style_figure(self._view, self._colors)
            self._canvas.draw_idle()
        self._refresh_header()

    # ---------------------------------------------------------------- tabs

    def _ui_parameter_values(self) -> dict[str, str]:
        """Scenario values with effective reward defaults made explicit."""

        values = self.controller.parameter_values()
        task = self.controller.built.task
        reward_defaults = {
            "path_lateral_weight": task.reward_lateral_error,
            "path_heading_weight": task.reward_heading_error,
            "reward_progress": task.reward_progress,
            "reward_time": task.reward_time,
            "reward_lateral_improvement": task.reward_lateral_improvement,
            "reward_lateral_deviation_multiplier": (
                task.reward_lateral_deviation_multiplier
            ),
            "reward_heading_improvement": task.reward_heading_improvement,
            "reward_articulation": task.reward_articulation,
            "reward_steering_rate": task.reward_steering_rate,
            "reward_success": task.reward_success,
            "reward_collision": task.reward_collision,
            "reward_jackknife": task.reward_jackknife,
            "reward_out_of_bounds": task.reward_out_of_bounds,
        }
        for key, value in reward_defaults.items():
            if not values[key]:
                values[key] = f"{value:g}"
        return values

    def _build_scenario_tab(self, notebook: ttk.Notebook) -> None:
        outer = ttk.Frame(notebook)
        self._scenario_tab = outer
        notebook.add(outer, text="3  Advanced scenario")
        # The parameter groups are taller than the window, so they scroll.
        canvas = tk.Canvas(outer, highlightthickness=0, width=380)
        style_canvas(canvas, self._colors)
        self._scenario_canvas = canvas
        scrollbar = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tab = ttk.Frame(canvas, padding=8)
        window = canvas.create_window((0, 0), window=tab, anchor=tk.NW)
        tab.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(window, width=event.width)
        )
        values = self._ui_parameter_values()
        for group in GROUPS:
            frame = ttk.LabelFrame(tab, text=group, padding=6)
            frame.pack(fill=tk.X, pady=(0, 6))
            frame.columnconfigure(1, weight=1)
            row = 0
            if group == PHYSICS_GROUP:
                ttk.Label(frame, text=PHYSICS_GROUP_NOTE, style="Warning.TLabel").grid(
                    row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, 4)
                )
                row += 1
            for spec in PARAMETERS:
                if spec.group != group:
                    continue
                variable = tk.StringVar(value=values[spec.key])
                self._parameter_vars[spec.key] = variable
                if spec.key == "obstacles":
                    # Boxes get their own editor; the text stays the value
                    # that Apply, Save, and Load work with.
                    self._build_obstacle_editor(frame, variable)
                    continue
                ttk.Label(frame, text=spec.label).grid(
                    row=row, column=0, sticky=tk.W, padx=(0, 6), pady=1
                )
                self._parameter_widget(frame, spec, variable).grid(
                    row=row, column=1, sticky=tk.EW, pady=1
                )
                ttk.Label(frame, text=spec.unit).grid(
                    row=row, column=2, sticky=tk.W, padx=(4, 0)
                )
                row += 1
        ttk.Label(
            tab,
            text="Blank = value from the base specification\n"
            "(blank randomization = off).\n"
            "Ranges are 'minimum, maximum'.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(0, 6))
        buttons = ttk.Frame(tab)
        buttons.pack(fill=tk.X)
        self._apply_button = ttk.Button(
            buttons, text="Apply", style="Accent.TButton", command=self._on_apply
        )
        self._apply_button.pack(side=tk.LEFT)
        ttk.Button(
            buttons, text="Save scenario\N{HORIZONTAL ELLIPSIS}", command=self._on_save
        ).pack(side=tk.LEFT, padx=4)
        self._load_button = ttk.Button(
            buttons, text="Load scenario\N{HORIZONTAL ELLIPSIS}", command=self._on_load
        )
        self._load_button.pack(side=tk.LEFT)

    def _build_obstacle_editor(
        self, frame: ttk.LabelFrame, variable: tk.StringVar
    ) -> None:
        """List of boxes with click-to-place, typed placement, and removal."""

        self._obstacle_text = variable
        ttk.Label(
            frame,
            text="Tick the box below, then click the top-down view.",
            style="Muted.TLabel",
        ).grid(row=0, column=0, columnspan=4, sticky=tk.W)
        self._placing = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame, text="Click the map to place", variable=self._placing
        ).grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(2, 4))
        self._obstacle_fields: dict[str, tk.StringVar] = {}
        for index, (name, default) in enumerate(
            (("Length", "1"), ("Width", "1"), ("Height", "1.5"), ("Turn (deg)", "0"))
        ):
            field = tk.StringVar(value=default)
            self._obstacle_fields[name] = field
            ttk.Label(frame, text=name).grid(
                row=2 + index // 2, column=2 * (index % 2), sticky=tk.W, padx=(0, 4)
            )
            ttk.Entry(frame, textvariable=field, width=6).grid(
                row=2 + index // 2, column=2 * (index % 2) + 1, sticky=tk.W, pady=1
            )
        typed = ttk.Frame(frame)
        typed.grid(row=4, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        for name in ("x", "y"):
            field = tk.StringVar()
            self._obstacle_fields[name] = field
            ttk.Label(typed, text=name).pack(side=tk.LEFT)
            ttk.Entry(typed, textvariable=field, width=6).pack(
                side=tk.LEFT, padx=(2, 6)
            )
        ttk.Button(typed, text="Add at x, y", command=self._on_add_obstacle).pack(
            side=tk.LEFT
        )
        self._obstacle_list = tk.Listbox(frame, height=4, exportselection=False)
        style_listbox(self._obstacle_list, self._colors)
        self._obstacle_list.grid(row=5, column=0, columnspan=4, sticky=tk.EW, pady=4)
        buttons = ttk.Frame(frame)
        buttons.grid(row=6, column=0, columnspan=4, sticky=tk.W)
        ttk.Button(
            buttons, text="Remove selected", command=self._on_remove_obstacle
        ).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Clear all", command=self._on_clear_obstacles).pack(
            side=tk.LEFT, padx=4
        )
        chooser = ttk.Frame(frame)
        chooser.grid(row=7, column=0, columnspan=4, sticky=tk.EW, pady=(6, 0))
        ttk.Label(chooser, text="Layout").pack(side=tk.LEFT)
        try:
            self._layouts = {item.name: item for item in load_obstacle_layouts()}
        except PresetError:
            self._layouts = {}
        self._layout_choice = tk.StringVar()
        self._layout_selector = ttk.Combobox(
            chooser,
            textvariable=self._layout_choice,
            values=tuple(self._layouts),
            state="readonly",
            width=30,
        )
        self._layout_selector.pack(side=tk.LEFT, padx=4, fill=tk.X, expand=True)
        self._layout_selector.bind("<<ComboboxSelected>>", self._on_layout_chosen)
        variable.trace_add("write", lambda *_: self._refresh_obstacle_list())
        self._refresh_obstacle_list()

    def _on_layout_chosen(self, _event: object = None) -> None:
        """Replace the obstacles with the chosen named layout and show it."""

        layout = self._layouts.get(self._layout_choice.get())
        if layout is None:
            return
        replaced = len(self.controller.scenario.obstacle_layouts)
        self._set_obstacles(layout.obstacles)
        if tuple(self.controller.scenario.obstacles) == layout.obstacles:
            self._status_bar.set(
                f"Showing obstacle layout: {layout.name}"
                + (
                    f" (replaced the scenario's {replaced} per-episode layouts;"
                    " reload the scenario or preset to get them back)"
                    if replaced
                    else ""
                )
            )

    def _refresh_obstacle_list(self) -> None:
        """Show one readable line per box in the obstacle text."""

        try:
            boxes = parse_obstacles(self._obstacle_text.get())
        except ControllerError:
            return
        self._obstacle_list.delete(0, tk.END)
        for index, box in enumerate(boxes, start=1):
            self._obstacle_list.insert(
                tk.END,
                f"{index}: at ({box.x:g}, {box.y:g}) m, "
                f"{box.length:g} x {box.width:g} m, {degrees(box.yaw):g} deg",
            )

    def _new_obstacle(self, x: float, y: float) -> Obstacle:
        """A box at *x*, *y* with the size typed in the editor."""

        def number(name: str) -> float:
            text = self._obstacle_fields[name].get().strip()
            try:
                return float(text)
            except ValueError:
                raise ControllerError(f"{name}: '{text}' is not a number") from None

        try:
            return Obstacle(
                x,
                y,
                number("Length"),
                number("Width"),
                yaw=radians(number("Turn (deg)")),
                height=number("Height"),
            )
        except ValueError as error:
            raise ControllerError(str(error)) from None

    def _set_obstacles(self, boxes: tuple[Obstacle, ...]) -> None:
        """Apply a new list of boxes; a refused list changes nothing."""

        def apply() -> None:
            replaced = len(self.controller.scenario.obstacle_layouts)
            self.controller.set_obstacles(boxes)
            self._obstacle_text.set(format_obstacles(boxes))
            self._rebuild_view()
            if replaced:
                self._status_bar.set(
                    f"The scenario's {replaced} per-episode obstacle layouts were"
                    f" replaced by this one fixed set of {len(boxes)} obstacle(s)."
                    " Reload the scenario or preset to get them back."
                )

        self._guard(apply)()

    def _current_obstacles(self) -> tuple[Obstacle, ...]:
        return tuple(self.controller.scenario.obstacles)

    def _on_add_obstacle(self) -> None:
        def add() -> None:
            position = []
            for name in ("x", "y"):
                text = self._obstacle_fields[name].get().strip()
                try:
                    position.append(float(text))
                except ValueError:
                    raise ControllerError(
                        f"{name}: enter a position in metres"
                    ) from None
            box = self._new_obstacle(position[0], position[1])
            self._set_obstacles((*self._current_obstacles(), box))

        self._guard(add)()

    def _on_remove_obstacle(self) -> None:
        chosen = self._obstacle_list.curselection()
        if not chosen:
            self._status_bar.set("Select a box in the list first")
            return
        boxes = list(self._current_obstacles())
        if chosen[0] < len(boxes):
            del boxes[chosen[0]]
            self._set_obstacles(tuple(boxes))

    def _on_clear_obstacles(self) -> None:
        self._set_obstacles(())

    def _on_view_click(self, event: Any) -> None:
        """Place a box where the top-down view was clicked."""

        if (
            not self._placing.get()
            or event.xdata is None
            or event.ydata is None
            or event.inaxes is not self._view.axes
        ):
            return
        if self.controller.busy:
            self._status_bar.set("Boxes cannot be placed while a run is active")
            return

        def place() -> None:
            point = self._view.dock_point(float(event.xdata), float(event.ydata))
            box = self._new_obstacle(round(point.x, 2), round(point.y, 2))
            self._set_obstacles((*self._current_obstacles(), box))

        self._guard(place)()

    @staticmethod
    def _parameter_widget(
        parent: tk.Misc, spec: ParameterSpec, variable: tk.StringVar
    ) -> tk.Widget:
        if spec.kind == "choice":
            return ttk.Combobox(
                parent,
                textvariable=variable,
                values=spec.choices,
                state="readonly",
                width=14,
            )
        return ttk.Entry(parent, textvariable=variable, width=16)

    def _build_training_tab(
        self,
        notebook: ttk.Notebook,
        *,
        timesteps: int,
        learning_rate: float | None,
        purpose: str,
    ) -> None:
        tab = ttk.Frame(notebook, padding=8)
        self._training_tab = tab
        notebook.add(tab, text="1  Train PPO")
        ttk.Label(
            tab,
            text="Configure one reproducible PPO run. Models are saved automatically.",
            style="Muted.TLabel",
            wraplength=330,
        ).pack(anchor=tk.W, pady=(0, 6))

        if self.controller.initial_policy is not None:
            ttk.Label(
                tab,
                text=f"Warm start: {self.controller.initial_policy.name}",
                wraplength=330,
            ).pack(anchor=tk.W, pady=(0, 6))

        presets = ttk.Frame(tab)
        presets.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(presets, text="Preset").pack(side=tk.LEFT)
        self._preset_choice = tk.StringVar()
        self._preset_selector = ttk.Combobox(
            presets, textvariable=self._preset_choice, state="readonly", width=22
        )
        self._preset_selector.pack(side=tk.LEFT, padx=4, fill=tk.X, expand=True)
        self._preset_selector.bind("<<ComboboxSelected>>", self._on_preset_chosen)
        self._save_preset_button = ttk.Button(
            presets,
            text="Save as\N{HORIZONTAL ELLIPSIS}",
            style="Ghost.TButton",
            command=self._on_save_preset,
        )
        self._save_preset_button.pack(side=tk.LEFT)

        settings = ttk.Notebook(tab)
        settings.pack(fill=tk.X)
        setup = ttk.Frame(settings, padding=6)
        ppo = ttk.Frame(settings, padding=6)
        rewards = ttk.Frame(settings, padding=6)
        settings.add(setup, text="Run")
        settings.add(ppo, text="PPO")
        settings.add(rewards, text="Rewards")

        form = setup
        form.columnconfigure(1, weight=1)
        self._method = tk.StringVar(value="ppo")
        self._training_backend = tk.StringVar(value=BACKENDS[0])
        self._runs = tk.StringVar(value="1")
        self._timesteps = tk.StringVar(value=str(timesteps))
        self._training_seed = tk.StringVar(value="0")
        self._purpose = tk.StringVar(value=purpose)
        self._max_episode_steps = tk.StringVar(
            value=str(max(900, self.controller.built.task.max_episode_steps))
        )
        self._checkpoint_interval = tk.StringVar(value="20000")
        self._device = tk.StringVar(value="cpu")
        self._evaluation_episodes = tk.StringVar(value="20")
        self._evaluate_2d = tk.BooleanVar(value=True)
        self._evaluate_3d = tk.BooleanVar(value=False)
        self._render_training_3d = tk.BooleanVar(value=False)
        # Compatibility alias for callers of the former shared render switch.
        self._render_3d = self._render_training_3d
        ttk.Label(form, text="Simulator").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6)
        )
        selector = ttk.Frame(form)
        selector.grid(row=0, column=1, sticky=tk.EW, pady=1)
        self._training_backend_buttons: dict[str, ttk.Radiobutton] = {}
        for column, backend in enumerate(BACKENDS):
            selector.columnconfigure(column, weight=1)
            button = ttk.Radiobutton(
                selector,
                text=backend.upper(),
                variable=self._training_backend,
                value=backend,
            )
            button.grid(row=0, column=column, sticky=tk.W, padx=(0, 12))
            self._training_backend_buttons[backend] = button
        entries: tuple[tuple[str, tk.StringVar, str], ...] = (
            ("Experiment name", self._purpose, "entry"),
            ("Timesteps", self._timesteps, "entry"),
            ("Training seed", self._training_seed, "entry"),
            ("Independent runs", self._runs, "entry"),
            ("Episode step limit", self._max_episode_steps, "entry"),
            ("Save every N steps", self._checkpoint_interval, "entry"),
            ("Device", self._device, "device"),
            ("Evaluate after training", self._evaluation_episodes, "entry"),
        )
        self._training_entries: list[tk.Widget] = []
        for row, (label, variable, kind) in enumerate(entries, start=1):
            ttk.Label(form, text=label).grid(
                row=row, column=0, sticky=tk.W, padx=(0, 6)
            )
            if kind == "device":
                entry: tk.Widget = ttk.Combobox(
                    form,
                    textvariable=variable,
                    values=("cpu", "auto", "mps", "cuda"),
                    state="readonly",
                    width=12,
                )
            else:
                entry = ttk.Entry(form, textvariable=variable, width=14)
            entry.grid(row=row, column=1, sticky=tk.EW, pady=1)
            self._training_entries.append(entry)
        tests = ttk.Frame(form)
        tests.grid(
            row=len(entries) + 1,
            column=0,
            columnspan=2,
            sticky=tk.W,
            pady=(4, 0),
        )
        ttk.Label(tests, text="Evaluation simulator:").pack(side=tk.LEFT)
        self._evaluation_buttons: list[ttk.Checkbutton] = []
        for text, test_variable in (
            ("2D", self._evaluate_2d),
            ("3D", self._evaluate_3d),
        ):
            evaluation_button = ttk.Checkbutton(
                tests, text=text, variable=test_variable
            )
            evaluation_button.pack(side=tk.LEFT, padx=(6, 0))
            self._evaluation_buttons.append(evaluation_button)
        self._training_render_button = ttk.Checkbutton(
            form,
            text="Render live MuJoCo frames (slow)",
            variable=self._render_training_3d,
        )
        self._training_render_button.grid(
            row=len(entries) + 2, column=0, columnspan=2, sticky=tk.W, pady=(3, 0)
        )

        ppo.columnconfigure(1, weight=1)
        self._ppo_vars: dict[str, tk.StringVar] = {}
        self._normalize_advantage = tk.BooleanVar(value=True)
        for row, (key, label, default) in enumerate(PPO_FIELDS):
            value = (
                str(learning_rate)
                if key == "learning_rate" and learning_rate is not None
                else default
            )
            variable = tk.StringVar(value=value)
            self._ppo_vars[key] = variable
            ttk.Label(ppo, text=label).grid(row=row, column=0, sticky=tk.W, padx=(0, 6))
            entry = ttk.Entry(ppo, textvariable=variable, width=14)
            entry.grid(row=row, column=1, sticky=tk.EW, pady=1)
            self._training_entries.append(entry)
        normalize = ttk.Checkbutton(
            ppo,
            text="Normalize advantages",
            variable=self._normalize_advantage,
        )
        normalize.grid(row=len(PPO_FIELDS), column=0, columnspan=2, sticky=tk.W)
        self._training_entries.append(normalize)

        rewards.columnconfigure(1, weight=1)
        self._reward_entries: dict[str, ttk.Entry] = {}
        specs = {spec.key: spec for spec in PARAMETERS}
        for row, key in enumerate(TRAINING_REWARD_KEYS):
            spec = specs[key]
            ttk.Label(rewards, text=spec.label).grid(
                row=row, column=0, sticky=tk.W, padx=(0, 6)
            )
            entry = ttk.Entry(rewards, textvariable=self._parameter_vars[key], width=14)
            entry.grid(row=row, column=1, sticky=tk.EW, pady=1)
            self._reward_entries[key] = entry
        self._reward_mode = ttk.Label(
            rewards,
            style="Muted.TLabel",
            wraplength=300,
        )
        self._reward_mode.grid(
            row=len(TRAINING_REWARD_KEYS), column=0, columnspan=2, sticky=tk.W
        )

        buttons = ttk.Frame(tab)
        buttons.pack(fill=tk.X, pady=(10, 8))
        self._train_button = ttk.Button(
            buttons,
            text="Start training",
            style="Accent.TButton",
            command=self._on_start_training,
        )
        self._train_button.pack(side=tk.LEFT)
        self._train_stop_button = ttk.Button(
            buttons,
            text="Stop",
            style="Danger.TButton",
            command=self._guard(self.controller.stop_training),
        )
        self._train_stop_button.pack(side=tk.LEFT, padx=4)
        self._export_button = ttk.Button(
            buttons,
            text="Save portable model\N{HORIZONTAL ELLIPSIS}",
            command=self._on_export,
        )
        self._export_button.pack(side=tk.LEFT)
        self._progress = ttk.Progressbar(tab, mode="determinate", maximum=1.0)
        self._progress.pack(fill=tk.X)
        self._training_status = ScrolledText(
            tab,
            width=37,
            height=5,
            wrap=tk.WORD,
            font="TkDefaultFont",
            state=tk.DISABLED,
        )
        self._training_status.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def _build_test_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=8)
        self._test_tab = tab
        notebook.add(tab, text="2  Models & Evaluate")

        models = ttk.LabelFrame(tab, text="Saved PPO models", padding=6)
        models.pack(fill=tk.BOTH, expand=True)
        self._model_tree = ttk.Treeview(
            models,
            columns=("run", "checkpoint", "sim", "status"),
            show="headings",
            height=7,
            selectmode="browse",
        )
        self._model_tree.heading("run", text="Experiment")
        self._model_tree.heading("checkpoint", text="Checkpoint")
        self._model_tree.heading("sim", text="Sim")
        self._model_tree.heading("status", text="Status")
        self._model_tree.column("run", width=145, stretch=True)
        self._model_tree.column("checkpoint", width=95, stretch=False)
        self._model_tree.column("sim", width=38, stretch=False)
        self._model_tree.column("status", width=60, stretch=False)
        self._model_tree.pack(fill=tk.BOTH, expand=True)
        self._model_tree.bind("<<TreeviewSelect>>", self._on_model_selected)
        model_buttons = ttk.Frame(models)
        model_buttons.pack(fill=tk.X, pady=(4, 0))
        self._refresh_models_button = ttk.Button(
            model_buttons, text="Refresh", command=self._refresh_saved_models
        )
        self._refresh_models_button.pack(side=tk.LEFT)
        self._browse_button = ttk.Button(
            model_buttons,
            text="Open checkpoint\N{HORIZONTAL ELLIPSIS}",
            command=self._on_browse,
        )
        self._browse_button.pack(side=tk.LEFT, padx=4)
        self._load_result_button = ttk.Button(
            model_buttons,
            text="Open portable model\N{HORIZONTAL ELLIPSIS}",
            command=self._on_load_result,
        )
        self._load_result_button.pack(side=tk.LEFT)

        self._policy_file = tk.StringVar()
        self._bundle_text = tk.StringVar(value="No model selected")
        ttk.Label(
            models,
            textvariable=self._bundle_text,
            style="Muted.TLabel",
            wraplength=330,
        ).pack(anchor=tk.W, pady=(4, 0))

        evaluation = ttk.LabelFrame(tab, text="Evaluate", padding=6)
        evaluation.pack(fill=tk.X, pady=(6, 0))
        evaluation.columnconfigure(1, weight=1)
        form = evaluation
        form.columnconfigure(1, weight=1)
        self._episodes = tk.StringVar(value="1")
        self._test_seed = tk.StringVar(value="0")
        self._test_backend = tk.StringVar(value=BACKENDS[0])
        self._evaluation_target = tk.StringVar(value="Saved PPO model")
        self._policy_choice = tk.StringVar(value=POLICY_FILE)
        ttk.Label(form, text="Controller").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6)
        )
        self._target_selector = ttk.Combobox(
            form,
            textvariable=self._evaluation_target,
            values=(
                "Saved PPO model",
                "Loaded portable model",
                "NMPC",
                "LQR",
                "No-steering baseline",
            ),
            state="readonly",
        )
        self._target_selector.grid(row=0, column=1, sticky=tk.EW, pady=1)
        ttk.Label(form, text="Simulator").grid(
            row=1, column=0, sticky=tk.W, padx=(0, 6)
        )
        backend_selector = ttk.Frame(form)
        backend_selector.grid(row=1, column=1, sticky=tk.EW, pady=1)
        self._test_backend_buttons: dict[str, ttk.Radiobutton] = {}
        for column, backend in enumerate(BACKENDS):
            backend_selector.columnconfigure(column, weight=1)
            button = ttk.Radiobutton(
                backend_selector,
                text=backend.upper(),
                variable=self._test_backend,
                value=backend,
            )
            button.grid(row=0, column=column, sticky=tk.W, padx=(0, 12))
            self._test_backend_buttons[backend] = button
        self._test_entries: list[ttk.Entry] = []
        for row, (label, variable) in enumerate(
            (("Episodes", self._episodes), ("Seed", self._test_seed)), start=2
        ):
            ttk.Label(form, text=label).grid(
                row=row, column=0, sticky=tk.W, padx=(0, 6)
            )
            entry = ttk.Entry(form, textvariable=variable, width=14)
            entry.grid(row=row, column=1, sticky=tk.EW, pady=1)
            self._test_entries.append(entry)
        self._render_test_3d = tk.BooleanVar(value=True)
        self._test_render_button = ttk.Checkbutton(
            form, text="Render live MuJoCo frames", variable=self._render_test_3d
        )
        self._test_render_button.grid(
            row=4, column=0, columnspan=2, sticky=tk.W, pady=(3, 0)
        )
        # Kept for the refresh-state code; selection is now one clear combobox.
        self._policy_buttons: dict[str, ttk.Radiobutton] = {}
        self._policy_file_entry = ttk.Entry(form, textvariable=self._policy_file)

        buttons = ttk.Frame(tab)
        buttons.pack(fill=tk.X, pady=(8, 0))
        self._test_button = ttk.Button(
            buttons,
            text="Run test",
            style="Accent.TButton",
            command=self._on_start_test,
        )
        self._test_button.pack(side=tk.LEFT)
        self._test_stop_button = ttk.Button(
            buttons,
            text="Stop",
            style="Danger.TButton",
            command=self._guard(self.controller.stop_test),
        )
        self._test_stop_button.pack(side=tk.LEFT, padx=4)
        self._test_text = tk.StringVar()
        ttk.Label(
            tab,
            textvariable=self._test_text,
            justify=tk.LEFT,
            anchor=tk.NW,
            wraplength=320,
        ).pack(fill=tk.X, pady=(6, 0))
        ttk.Label(tab, text="Results").pack(anchor=tk.W, pady=(6, 0))
        results = ttk.Frame(tab)
        results.pack(fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(results, orient=tk.HORIZONTAL)
        self._results = tk.Listbox(
            results, height=8, width=44, xscrollcommand=scrollbar.set
        )
        style_listbox(self._results, self._colors)
        scrollbar.configure(command=self._results.xview)
        scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self._results.pack(fill=tk.BOTH, expand=True)
        self._refresh_saved_models()

    # ---------------------------------------------------------------- view

    def _rebuild_view(self) -> None:
        """Create a fresh top-down view for the controller's built scenario."""

        import matplotlib

        # TopDownView makes its figure through pyplot.  The non-interactive
        # backend keeps pyplot from opening a window of its own; the figure
        # is then re-homed in a Tk canvas inside this window.
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        from trailer_docking.visualization.topdown import TopDownView

        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
        if self._view is not None:
            plt.close(self._view.figure)
        built = self.controller.built
        self._view = TopDownView(built.vehicle, built.dock)
        self._idle_obstacles = tuple(built.obstacles)
        self._view.set_obstacles(self._idle_obstacles)
        self._shown_obstacles = self._idle_obstacles
        self._view.figure.set_layout_engine("tight")
        style_figure(self._view, self._colors)
        self._refresh_header()
        self._canvas = FigureCanvasTkAgg(self._view.figure, master=self._view_frame)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas.mpl_connect("button_press_event", self._on_view_click)
        self._shown_state = None
        self._shown_route = ()
        preview = self.controller.preview_state()
        # A yard scenario starts anywhere in a wide area, so fitting the view
        # to the centre start would leave most episodes off screen: show the
        # whole operating region instead.
        if (
            self.controller.scenario.randomization.mirror_starts
            or self._view.shows_service_center
        ):
            from trailer_docking.environments.task import workspace_bounds

            self._view.set_view_bounds(
                *workspace_bounds(
                    preview.tractor_pose, built.dock.geometry, built.task, built.vehicle
                )
            )
        self._view.update(preview, note="start-pose preview")
        self._view.clear_trail()
        self._idle_route = self.controller.preview_route()
        self._canvas.draw_idle()
        self._shown_frame = None
        if self._showing_3d():
            self._preview_3d()

    def _showing_3d(self) -> bool:
        return bool(self._displays.index(self._displays.select()) == 1)

    def _show_frame(self, frame: Any) -> None:
        """Put one rendered RGB image into the 3D tab."""

        from PIL import Image, ImageTk

        self._raw_3d_frame = frame
        image = Image.fromarray(frame)
        width = self._frame_3d.winfo_width() - 16
        height = self._frame_3d.winfo_height() - 16
        if width > 10 and height > 10:
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            self._rendered_3d_size = (width, height)
        self._photo = ImageTk.PhotoImage(image, master=self.root)
        self._image_3d.configure(image=self._photo, text="")

    def _on_3d_panel_resized(self, event: tk.Event) -> None:
        """Debounce panel resizes and refit the latest frame without cropping."""

        if self._raw_3d_frame is None or event.width <= 10 or event.height <= 10:
            return
        requested = (event.width - 16, event.height - 16)
        if requested == self._rendered_3d_size:
            return
        if self._resize_3d_after_id is not None:
            self.root.after_cancel(self._resize_3d_after_id)
        self._resize_3d_after_id = self.root.after(75, self._refit_3d_frame)

    def _refit_3d_frame(self) -> None:
        self._resize_3d_after_id = None
        if not self._closed and self._raw_3d_frame is not None:
            self._show_frame(self._raw_3d_frame)

    def _preview_3d(self) -> None:
        """Render the idle scene; a failure becomes a message, not a dialog."""

        try:
            self._show_frame(
                self.controller.preview_frame(show_route=self._show_route.get())
            )
        except ControllerError as error:
            self._photo = None
            self._raw_3d_frame = None
            self._image_3d.configure(image="", text=str(error))

    def _on_route_toggled(self) -> None:
        """Show or hide the route in both displays, including live 3D runs."""

        from trailer_docking.visualization.render3d import display

        display.show_route = bool(self._show_route.get())
        if self._showing_3d() and not self.controller.busy:
            self._preview_3d()

    def _on_display_changed(self, _event: object = None) -> None:
        if self._showing_3d() and not self.controller.busy:
            self._preview_3d()

    def _refresh_view(self) -> None:
        changed = False
        state = self.controller.spectator_state
        if state is not None and state is not self._shown_state:
            previous = self._shown_state
            # Training is only polled, so a new episode can show a later time
            # than the last one seen; its new route marks it as well.
            episode_route = self.controller.spectator_route
            if (
                previous is None
                or state.simulation_time < previous.simulation_time
                or episode_route != self._trail_route
            ):
                self._view.clear_trail()
            self._trail_route = episode_route
            self._view.update(state)
            self._shown_state = state
            changed = True
        # With obstacle layouts every episode has its own obstacles; draw
        # the ones of the episode being shown.
        obstacles = self.controller.spectator_obstacles
        if obstacles is None:
            obstacles = self._idle_obstacles
        if obstacles is not self._shown_obstacles:
            self._view.set_obstacles(obstacles)
            self._shown_obstacles = obstacles
            changed = True
        route = None
        if self._show_route.get():
            # Before any run, show the route the chosen planner would draw.
            route = self.controller.spectator_route or self._idle_route
        if route is not self._shown_route:
            self._view.set_route(route)
            self._shown_route = route
            changed = True
        if changed:
            self._canvas.draw_idle()
        frame = self.controller.spectator_frame
        if frame is not None and frame is not self._shown_frame:
            self._shown_frame = frame
            if self._showing_3d():
                self._show_frame(frame)
        elif frame is None and self.controller.busy and self._photo is not None:
            # A run without 3D pictures started: a picture left over from an
            # earlier run or preview would look like the current one.
            self._shown_frame = None
            self._photo = None
            self._raw_3d_frame = None
            self._image_3d.configure(
                image="",
                text="This run has no 3D picture.\n"
                "It is on the 2D simulator, or 3D rendering is switched off.\n"
                "See the top-down tab.",
            )

    # ------------------------------------------------------------- actions

    def _guard(self, action: Callable[[], None]) -> Callable[[], None]:
        """Wrap a button command so controller errors become a dialog."""

        def run() -> None:
            try:
                action()
            except (ControllerError, ValueError, OSError) as error:
                messagebox.showerror("Docking control", str(error), parent=self.root)

        return run

    def _sync_parameter_fields(self) -> None:
        for key, value in self._ui_parameter_values().items():
            self._parameter_vars[key].set(value)

    def _on_apply(self) -> None:
        def apply() -> None:
            self.controller.apply_parameters(
                {key: variable.get() for key, variable in self._parameter_vars.items()}
            )
            self._sync_parameter_fields()
            self._rebuild_view()

        self._guard(apply)()

    def _on_save(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save scenario",
            defaultextension=".yaml",
            filetypes=SCENARIO_FILETYPES,
        )
        if path:
            self._guard(lambda: self._saved(self.controller.save_scenario(path)))()

    def _saved(self, path: Path) -> None:
        self._status_bar.set(f"Saved scenario to {path}")

    def _on_load(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Load scenario", filetypes=SCENARIO_FILETYPES
        )
        if not path:
            return

        def load() -> None:
            self.controller.load_scenario(path)
            self._sync_parameter_fields()
            self._rebuild_view()

        self._guard(load)()

    def _on_browse(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a saved policy", filetypes=POLICY_FILETYPES
        )
        if path:
            self._chosen_model = Path(path)
            self._model_tree.selection_remove(*self._model_tree.selection())
            self._policy_file.set(path)
            self._policy_choice.set(POLICY_FILE)
            self._evaluation_target.set("Saved PPO model")
            self._bundle_text.set(f"Selected checkpoint: {path}")

    def _refresh_saved_models(self) -> None:
        """Rebuild the model browser from checkpoints already on disk."""

        # A refresh only redraws the list.  The model chosen before stays
        # chosen, and the Controller selector is never changed here: it may
        # be set to NMPC, LQR, or a model opened from a file.
        chosen = self._chosen_model
        self._model_tree.delete(*self._model_tree.get_children())
        self._saved_policy_paths.clear()
        self._shipped_bundle_paths.clear()
        selected_item = ""
        # Bundles shipped with the repository come first; selecting one loads
        # it together with its scenario.
        for index, shipped in enumerate(shipped_bundles(MODEL_DIRECTORY)):
            item = f"bundle-{index}"
            self._shipped_bundle_paths[item] = shipped.path
            if chosen is not None and _same_file(shipped.path, chosen):
                selected_item = item
            self._model_tree.insert(
                "",
                tk.END,
                iid=item,
                values=(shipped.title, "bundle", shipped.backend or "?", "shipped"),
            )
        for index, policy in enumerate(self.controller.saved_policies()):
            item = f"policy-{index}"
            self._saved_policy_paths[item] = policy.path
            self._model_tree.insert(
                "",
                tk.END,
                iid=item,
                values=(
                    policy.experiment_id,
                    policy.name,
                    policy.backend or "?",
                    policy.status or "?",
                ),
            )
            if chosen is not None and _same_file(policy.path, chosen):
                selected_item = item
        if selected_item:
            # Marks the row; the selection handler sees the same model and
            # changes nothing.
            self._model_tree.selection_set(selected_item)
            self._model_tree.see(selected_item)
        elif chosen is not None:
            pass  # chosen from a file that is not in the list
        elif self._saved_policy_paths:
            # Nothing chosen yet: offer the newest checkpoint.
            first = next(iter(self._saved_policy_paths))
            self._model_tree.selection_set(first)
            self._on_model_selected()
        elif not self._shipped_bundle_paths:
            self._bundle_text.set(
                "No checkpoints found. Complete a training run or open a checkpoint."
            )
        else:
            self._bundle_text.set("Select a shipped model or open a checkpoint.")

    def _on_model_selected(self, _event: object = None) -> None:
        selected = self._model_tree.selection()
        if not selected:
            return
        shipped = self._shipped_bundle_paths.get(selected[0])
        item_path = shipped or self._saved_policy_paths.get(selected[0])
        if (
            item_path is not None
            and self._chosen_model is not None
            and _same_file(item_path, self._chosen_model)
        ):
            return  # a refresh re-marked the model that is already chosen
        self._chosen_model = item_path
        if shipped is not None:
            loaded = self.controller.loaded_bundle
            if loaded is not None and _same_file(loaded.path, shipped):
                # Already loaded: only make it the test target again.
                self._show_loaded_bundle(loaded)
            else:
                self._load_bundle_file(shipped)
            return
        path = self._saved_policy_paths.get(selected[0])
        if path is None:
            return
        self._policy_file.set(path.as_posix())
        self._policy_choice.set(POLICY_FILE)
        self._evaluation_target.set("Saved PPO model")
        self._bundle_text.set(f"Selected checkpoint: {path}")

    # ------------------------------------------------------------ presets
    def _run_variables(self) -> dict[str, tk.StringVar]:
        return {
            "purpose": self._purpose,
            "timesteps": self._timesteps,
            "seed": self._training_seed,
            "runs": self._runs,
            "max_episode_steps": self._max_episode_steps,
            "checkpoint_interval": self._checkpoint_interval,
            "device": self._device,
            "backend": self._training_backend,
            "evaluation_episodes": self._evaluation_episodes,
        }

    def _evaluation_variables(self) -> dict[str, tk.StringVar]:
        return {
            "episodes": self._episodes,
            "seed": self._test_seed,
            "backend": self._test_backend,
        }

    def form_preset(self, name: str, note: str = "") -> Preset:
        """Everything the training and evaluation forms hold, as a preset."""

        flags = {
            "evaluate_2d": self._evaluate_2d,
            "evaluate_3d": self._evaluate_3d,
            "normalize_advantage": self._normalize_advantage,
        }
        run = {key: variable.get() for key, variable in self._run_variables().items()}
        run.update(
            {key: "true" if flag.get() else "false" for key, flag in flags.items()}
        )
        return Preset(
            name=name,
            note=note,
            scenario=self.controller.scenario.to_dict(),
            run=run,
            ppo={key: variable.get() for key, variable in self._ppo_vars.items()},
            rewards={
                key: self._parameter_vars[key].get() for key in TRAINING_REWARD_KEYS
            },
            evaluation={
                key: variable.get()
                for key, variable in self._evaluation_variables().items()
            },
        )

    def apply_preset(self, preset: Preset) -> None:
        """Load *preset* into the scenario and every form field it names.

        The scenario is validated first; if it is refused nothing changes.
        Fields a preset does not mention keep their current value.
        """

        if preset.scenario is not None:
            try:
                scenario = Scenario.from_dict(dict(preset.scenario))
            except ValueError as error:
                raise ControllerError(
                    f"preset {preset.name!r} has an invalid scenario: {error}"
                ) from error
            self.controller.replace_scenario(scenario)
            self._sync_parameter_fields()
            self._rebuild_view()
        flags = {
            "evaluate_2d": self._evaluate_2d,
            "evaluate_3d": self._evaluate_3d,
            "normalize_advantage": self._normalize_advantage,
        }
        for key, value in preset.run.items():
            if key in flags:
                flags[key].set(value == "true")
            elif key in self._run_variables():
                self._run_variables()[key].set(value)
        for key, value in preset.ppo.items():
            if key in self._ppo_vars:
                self._ppo_vars[key].set(value)
        for key, value in preset.rewards.items():
            if key in TRAINING_REWARD_KEYS and key in self._parameter_vars:
                self._parameter_vars[key].set(value)
        for key, value in preset.evaluation.items():
            if key in self._evaluation_variables():
                self._evaluation_variables()[key].set(value)

    def _refresh_presets(self, select: str = "") -> None:
        self._preset_paths = list_presets(self._preset_directory)
        self._preset_selector.configure(values=tuple(self._preset_paths))
        if select in self._preset_paths:
            self._preset_choice.set(select)

    def _on_preset_chosen(self, _event: object = None) -> None:
        path = self._preset_paths.get(self._preset_choice.get())
        if path is None:
            return

        def load() -> None:
            try:
                preset = load_preset(path)
            except PresetError as error:
                raise ControllerError(str(error)) from error
            self.apply_preset(preset)
            seed = f", training seed {preset.seed}" if preset.seed else ""
            self._status_bar.set(f"Loaded preset {preset.name}{seed}")

        self._guard(load)()

    def _on_save_preset(self) -> None:
        from tkinter import simpledialog

        name = simpledialog.askstring(
            "Save preset",
            "Name for these training settings (scenario, rewards, PPO, seeds):",
            initialvalue=self._preset_choice.get() or self._purpose.get(),
            parent=self.root,
        )
        if not name or not name.strip():
            return
        self._guard(lambda: self.save_preset(name.strip(), confirm=True))()

    def save_preset(self, name: str, *, confirm: bool = False) -> Path | None:
        """Write the current form as the named preset; returns its file."""

        note = ""
        existing_path = list_presets(self._preset_directory).get(name)
        if existing_path is not None:
            # The form has no note field, so replacing a preset keeps its note.
            with contextlib.suppress(PresetError):
                note = load_preset(existing_path).note
        preset = self.form_preset(name, note)
        try:
            try:
                path = save_preset(preset, self._preset_directory)
            except PresetError:
                existing = name in list_presets(self._preset_directory)
                if not existing:
                    raise
                if confirm and not messagebox.askyesno(
                    "Save preset", f"Replace the preset {name!r}?", parent=self.root
                ):
                    return None
                path = save_preset(preset, self._preset_directory, overwrite=True)
        except PresetError as error:
            raise ControllerError(str(error)) from error
        self._refresh_presets(select=preset.name)
        self._status_bar.set(f"Saved preset to {path}")
        return path

    def prefill(
        self,
        *,
        timesteps: int | None = None,
        learning_rate: float | None = None,
        purpose: str | None = None,
    ) -> None:
        """Set training fields that were given explicitly at start-up."""

        run = self._run_variables()
        if timesteps is not None:
            run["timesteps"].set(str(timesteps))
        if purpose is not None:
            run["purpose"].set(purpose)
        if learning_rate is not None:
            self._ppo_vars["learning_rate"].set(f"{learning_rate:g}")

    def _remember_session(self) -> None:
        """Write the form to the session file so a restart restores it."""

        if self._session_file is None:
            return
        with contextlib.suppress(PresetError, tk.TclError):
            save_last_session(self.form_preset("last session"), self._session_file)

    def _restore_session(self) -> None:
        if self._session_file is None:
            return
        preset = load_last_session(self._session_file)
        if preset is None:
            return
        try:
            self.apply_preset(preset)
        except (ControllerError, ValueError):
            return
        self._status_bar.set("Restored the settings of the previous session")

    def _on_start_training(self) -> None:
        self._remember_session()

        def start() -> None:
            # Reward fields are part of the scenario contract consumed by the
            # environment. Apply exactly the fields shown on the training tab
            # before creating the immutable training configuration.
            reward_keys = (
                GAUSSIAN_REWARD_KEYS
                if self.controller.built.task.gaussian_tracking_weights
                else TRAINING_REWARD_KEYS
            )
            self.controller.apply_parameters(
                {key: self._parameter_vars[key].get() for key in reward_keys}
            )
            backends = tuple(
                name
                for name, chosen in (
                    ("2d", self._evaluate_2d.get()),
                    ("3d", self._evaluate_3d.get()),
                )
                if chosen
            )
            episodes = _whole_number(
                self._evaluation_episodes.get(), "Test episodes per run", minimum=0
            )
            ppo = self._ppo_vars
            config = self.controller.make_training_config(
                method="ppo",
                backend=self._training_backend.get(),
                runs=_whole_number(self._runs.get(), "Number of runs", minimum=1),
                total_timesteps=_whole_number(
                    self._timesteps.get(), "Timesteps per run", minimum=1
                ),
                seed=_whole_number(self._training_seed.get(), "Seed", minimum=0),
                learning_rate=_number(
                    ppo["learning_rate"].get(), "Learning rate", minimum=0.0
                ),
                n_steps=_whole_number(ppo["n_steps"].get(), "Rollout steps", minimum=1),
                batch_size=_whole_number(
                    ppo["batch_size"].get(), "Batch size", minimum=1
                ),
                n_epochs=_whole_number(
                    ppo["n_epochs"].get(), "Epochs per rollout", minimum=1
                ),
                gamma=_number(ppo["gamma"].get(), "Discount", minimum=0.0),
                gae_lambda=_number(ppo["gae_lambda"].get(), "GAE lambda", minimum=0.0),
                clip_range=_number(
                    ppo["clip_range"].get(), "Policy clip range", minimum=0.0
                ),
                clip_range_vf=_optional_number(
                    ppo["clip_range_vf"].get(),
                    "Value clip range",
                    minimum=0.0,
                ),
                normalize_advantage=self._normalize_advantage.get(),
                entropy_coefficient=_number(
                    ppo["entropy_coefficient"].get(),
                    "Entropy coefficient",
                    minimum=0.0,
                ),
                value_coefficient=_number(
                    ppo["value_coefficient"].get(),
                    "Value-loss coefficient",
                    minimum=0.0,
                ),
                max_grad_norm=_number(
                    ppo["max_grad_norm"].get(),
                    "Maximum gradient norm",
                    minimum=0.0,
                ),
                target_kl=_optional_number(
                    ppo["target_kl"].get(), "Target KL", minimum=0.0
                ),
                device=self._device.get(),
                max_episode_steps=_whole_number(
                    self._max_episode_steps.get(), "Episode step limit", minimum=1
                ),
                checkpoint_interval=_whole_number(
                    self._checkpoint_interval.get(),
                    "Checkpoint interval",
                    minimum=1,
                ),
                purpose=self._purpose.get().strip(),
                evaluation_episodes=episodes if backends else 0,
                evaluation_backends=backends or ("2d",),
            )
            self.controller.start_training(
                config, show_3d=self._render_training_3d.get()
            )

        self._guard(start)()

    def _on_export(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export trained result",
            defaultextension=".dockpolicy.zip",
            filetypes=BUNDLE_FILETYPES,
        )
        if path:
            self._guard(
                lambda: self._status_bar.set(
                    f"Exported result to {self.controller.export_result(path)}"
                )
            )()

    def _on_load_result(self) -> None:
        options: dict[str, Any] = {}
        if MODEL_DIRECTORY.is_dir():
            # Start in the folder of bundles shipped with the repository.
            options["initialdir"] = str(MODEL_DIRECTORY)
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Load trained result",
            filetypes=BUNDLE_FILETYPES,
            **options,
        )
        if path:
            self._load_bundle_file(path)

    def _show_loaded_bundle(self, bundle: Any) -> None:
        """Make the loaded portable model the test target and describe it."""

        self._bundle_text.set(f"Loaded: {bundle.description()}\n{bundle.summary()}")
        self._policy_choice.set(POLICY_BUNDLE)
        self._evaluation_target.set("Loaded portable model")

    def _load_bundle_file(self, path: str | Path) -> None:
        """Load a policy bundle, adopt its scenario, and show what it records."""

        def load() -> None:
            bundle = self.controller.load_result(path)
            self._chosen_model = Path(path)
            if not any(
                _same_file(path, shipped)
                for shipped in self._shipped_bundle_paths.values()
            ):
                self._model_tree.selection_remove(*self._model_tree.selection())
            self._show_loaded_bundle(bundle)
            self._sync_parameter_fields()
            self._rebuild_view()
            self._status_bar.set(
                "Loaded result and its scenario"
                + (
                    ""
                    if bundle.fingerprint_matches
                    else " (base specifications changed since training)"
                )
            )

        self._guard(load)()

    def _on_start_test(self) -> None:
        def start() -> None:
            episodes = _whole_number(self._episodes.get(), "Episodes", minimum=1)
            seed = _whole_number(self._test_seed.get(), "Seed", minimum=0)
            target = self._evaluation_target.get()
            choice = {
                "Saved PPO model": POLICY_FILE,
                "Loaded portable model": POLICY_BUNDLE,
                "NMPC": POLICY_NMPC,
                "LQR": POLICY_LQR,
                "No-steering baseline": POLICY_BASELINE,
            }.get(target)
            if choice is None:
                raise ControllerError(f"unknown evaluation controller: {target}")
            policy_path: str | None = None
            if choice == POLICY_BUNDLE and self.controller.loaded_bundle is None:
                raise ControllerError("open a portable model first")
            if choice == POLICY_FILE:
                policy_path = self._policy_file.get().strip()
                if not policy_path:
                    raise ControllerError("choose a saved policy file first")
            self.controller.start_test(
                policy_path=policy_path,
                episodes=episodes,
                seed=seed,
                baseline=choice == POLICY_BASELINE,
                use_bundle=choice == POLICY_BUNDLE,
                method=(
                    "nmpc"
                    if choice == POLICY_NMPC
                    else "lqr"
                    if choice == POLICY_LQR
                    else "ppo"
                ),
                backend=self._test_backend.get(),
                show_3d=self._render_test_3d.get(),
            )

        self._guard(start)()

    # ---------------------------------------------------------------- loop

    def _tick(self) -> None:
        if self._closed:
            return
        try:
            self._refresh()
        finally:
            if not self._closed:
                self._after_id = self.root.after(REFRESH_MILLISECONDS, self._tick)

    def _refresh(self) -> None:
        controller = self.controller
        self._refresh_view()
        if self._displays.select() == str(self._metrics_frame):
            built = controller.built
            self._metrics_view.show_reward_configuration(
                built.task, built.dock.geometry.interior_width
            )
            self._metrics_view.refresh(controller.episode_history)

        training_lines = controller.training_status_lines()
        training = "\n".join(training_lines)
        if training != self._shown_training_status:
            scroll_top = self._training_status.yview()[0]
            self._training_status.configure(state=tk.NORMAL)
            self._training_status.delete("1.0", tk.END)
            self._training_status.insert("1.0", training)
            self._training_status.configure(state=tk.DISABLED)
            self._training_status.yview_moveto(scroll_top)
            self._shown_training_status = training
        progress = controller.training_progress
        fraction = 0.0
        if progress is not None and progress.total_timesteps > 0:
            fraction = min(progress.timesteps / progress.total_timesteps, 1.0)
        self._progress.configure(value=fraction)
        checkpoint = None if progress is None else progress.checkpoint_path
        checkpoint_key = None if checkpoint is None else str(checkpoint)
        if (
            not controller.busy
            and checkpoint_key != self._last_model_refresh_checkpoint
        ):
            self._last_model_refresh_checkpoint = checkpoint_key
            self._refresh_saved_models()

        testing = controller.test_status_lines()
        # The per-episode lines go in the list below; keep the summary short.
        self._test_text.set(
            "\n".join(line for line in testing if not line.startswith("Episode "))
        )
        results = controller.test_result_lines()
        if results != self._shown_results:
            self._results.delete(0, tk.END)
            for line in results:
                self._results.insert(tk.END, line)
            self._shown_results = results

        training_active = controller.training_active
        test_active = controller.test_status == "running"
        busy = controller.busy
        idle_state = tk.DISABLED if busy else tk.NORMAL
        for action_button in (
            self._apply_button,
            self._load_button,
            self._train_button,
            self._test_button,
            self._load_result_button,
        ):
            action_button.configure(state=idle_state)
        controlled_widgets: tuple[Any, ...] = (
            *self._training_backend_buttons.values(),
            *self._test_backend_buttons.values(),
            *self._policy_buttons.values(),
            *self._training_entries,
            *self._test_entries,
            self._policy_file_entry,
            self._browse_button,
            self._refresh_models_button,
            self._target_selector,
            self._training_render_button,
            self._test_render_button,
        )
        for controlled_widget in controlled_widgets:
            # A selector offers fixed choices: it is read-only, never free text.
            selector = isinstance(controlled_widget, ttk.Combobox)
            controlled_widget.configure(
                state="readonly" if selector and not busy else idle_state
            )
        weights = controller.built.task.gaussian_tracking_weights
        for key, entry in self._reward_entries.items():
            entry.configure(
                state=tk.DISABLED
                if weights and key not in GAUSSIAN_REWARD_KEYS
                else idle_state
            )
        self._reward_mode.configure(
            text=f"Gaussian tracking weights from the scenario YAML {weights}"
            if weights
            else ""
        )
        evaluations_enabled = False
        try:
            evaluations_enabled = int(self._evaluation_episodes.get()) > 0
        except ValueError:
            evaluations_enabled = True
        evaluation_state = (
            tk.NORMAL if not busy and evaluations_enabled else tk.DISABLED
        )
        for evaluation_button in self._evaluation_buttons:
            evaluation_button.configure(state=evaluation_state)
        self._export_button.configure(
            state=tk.NORMAL
            if not busy and controller.latest_bundle is not None
            else tk.DISABLED
        )
        self._train_stop_button.configure(
            state=tk.NORMAL if training_active else tk.DISABLED
        )
        self._test_stop_button.configure(
            state=tk.NORMAL if test_active else tk.DISABLED
        )
        if training_active:
            self._set_activity("Training", "Busy")
        elif test_active:
            self._set_activity("Evaluating", "Busy")
        elif busy:
            self._set_activity("Working", "Busy")
        else:
            self._set_activity("Idle", "Idle")
        training_head = training_lines[0] if training_lines else "Training: idle"
        testing_head = testing[0] if testing else "Test: idle"
        if busy:
            self._status_bar.set(f"{training_head}  |  {testing_head}")
            self._status_shows_activity = True
        elif self._status_shows_activity:
            self._status_bar.set(f"Ready  ({training_head}; {testing_head})")
            self._status_shows_activity = False

    def close(self) -> None:
        """Stop background work and destroy the window."""

        if self._closed:
            return
        self._remember_session()
        self._closed = True
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        if self._resize_3d_after_id is not None:
            self.root.after_cancel(self._resize_3d_after_id)
        self.controller.shutdown()
        if self._view is not None:
            import matplotlib.pyplot as plt

            plt.close(self._view.figure)
        self.root.destroy()


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m trailer_docking.ui.app",
        description="Control window for docking scenarios, training, and tests.",
    )
    parser.add_argument(
        "--scenario", type=Path, default=None, help="scenario YAML to open"
    )
    parser.add_argument(
        "--initial-policy",
        type=Path,
        help="PPO checkpoint for a weights-only warm start",
    )
    parser.add_argument(
        "--timesteps", type=int, default=200_000, help="prefill the training budget"
    )
    parser.add_argument(
        "--learning-rate", type=float, help="prefill the PPO learning rate"
    )
    parser.add_argument(
        "--purpose", default="ppo-ui", help="prefill the experiment name"
    )
    parser.add_argument(
        "--theme", choices=MODES, default=DEFAULT_MODE, help="window colours"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("."),
        help="directory under which training writes results and checkpoints",
    )
    parser.add_argument(
        "--smoke-test",
        type=float,
        default=None,
        metavar="SECONDS",
        help="open the window, close it after SECONDS, and exit with status 0",
    )
    arguments = parser.parse_args(argv)
    if arguments.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if arguments.learning_rate is not None and (
        not isfinite(arguments.learning_rate) or arguments.learning_rate <= 0
    ):
        parser.error("--learning-rate must be finite and positive")
    if not arguments.purpose.strip():
        parser.error("--purpose cannot be empty")
    return arguments


def _given(arguments: Sequence[str], flag: str) -> bool:
    """Whether *flag* was written on the command line."""

    return any(item == flag or item.startswith(flag + "=") for item in arguments)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the control window; returns a process exit status."""

    arguments = _arguments(argv)
    try:
        scenario = (
            Scenario.load(arguments.scenario)
            if arguments.scenario is not None
            else Scenario()
        )
        controller = AppController(
            scenario,
            output_root=arguments.output_root,
            initial_policy=arguments.initial_policy,
        )
    except (ConfigurationError, ValueError) as error:
        # Geometry validation errors are ValueErrors but not ConfigurationErrors.
        print(f"error: {error}")
        return 2

    root = tk.Tk()
    app = DockingApp(
        root,
        controller,
        timesteps=arguments.timesteps,
        learning_rate=arguments.learning_rate,
        purpose=arguments.purpose,
        theme=arguments.theme,
        session_file=last_session_path(),
        # An explicitly requested scenario wins over the remembered one.
        restore_session=arguments.scenario is None and arguments.smoke_test is None,
    )
    # Values given on the command line win over the remembered session.
    given = [str(item) for item in (sys.argv[1:] if argv is None else argv)]
    app.prefill(
        timesteps=arguments.timesteps if _given(given, "--timesteps") else None,
        learning_rate=(
            arguments.learning_rate if _given(given, "--learning-rate") else None
        ),
        purpose=arguments.purpose if _given(given, "--purpose") else None,
    )
    if arguments.smoke_test is not None:
        root.after(int(max(arguments.smoke_test, 0.0) * 1000), app.close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
