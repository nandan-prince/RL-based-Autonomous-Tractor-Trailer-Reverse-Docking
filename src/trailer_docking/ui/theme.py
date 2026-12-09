"""Visual theme of the control window: palette, fonts, and widget styles.

The window is plain Tk/ttk so it needs no extra dependency.  This module turns
the stock look into a flat, consistent one: a light and a dark palette, one
font family, card-like group boxes, an accent button for the primary action
of each page, and matching colours for the embedded Matplotlib view.

Nothing here changes behaviour; it only sets colours, fonts, and padding.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Literal

ThemeMode = Literal["light", "dark"]
MODES: tuple[ThemeMode, ...] = ("light", "dark")
DEFAULT_MODE: ThemeMode = "light"
FONT_CANDIDATES = (
    "Segoe UI Variable Text",
    "Segoe UI",
    "SF Pro Text",
    "Inter",
    "Helvetica Neue",
    "Noto Sans",
    "DejaVu Sans",
)
MONO_CANDIDATES = ("Cascadia Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono")
BASE_THEME = "clam"
"""The only stock ttk theme whose every element can be recoloured on all
platforms; the native Windows and macOS themes ignore most colour options."""


@dataclass(frozen=True, slots=True)
class Palette:
    """Colours of one theme mode."""

    mode: ThemeMode
    window: str
    surface: str
    surface_alt: str
    border: str
    text: str
    muted: str
    accent: str
    accent_hover: str
    accent_text: str
    danger: str
    danger_hover: str
    warning: str
    success: str
    field: str
    selection: str
    plot: str
    plot_grid: str
    tooltip: str
    tooltip_text: str


LIGHT = Palette(
    mode="light",
    window="#f3f5f8",
    surface="#ffffff",
    surface_alt="#e9edf2",
    border="#d5dbe3",
    text="#1b2430",
    muted="#5f6b7a",
    accent="#2563eb",
    accent_hover="#1d4fd7",
    accent_text="#ffffff",
    danger="#d92d20",
    danger_hover="#b42318",
    warning="#b54708",
    success="#12805c",
    field="#ffffff",
    selection="#dbe7ff",
    plot="#ffffff",
    plot_grid="#c9d1db",
    tooltip="#1b2430",
    tooltip_text="#f3f5f8",
)

DARK = Palette(
    mode="dark",
    window="#14181f",
    surface="#1c222b",
    surface_alt="#262e3a",
    border="#343e4d",
    text="#e6eaf0",
    muted="#9aa6b6",
    accent="#5b8cff",
    accent_hover="#7aa2ff",
    accent_text="#0d1320",
    danger="#f0564a",
    danger_hover="#f4776d",
    warning="#f5a524",
    success="#3ecf8e",
    field="#12161c",
    selection="#2b3f6b",
    plot="#1c222b",
    plot_grid="#3a4555",
    tooltip="#e6eaf0",
    tooltip_text="#14181f",
)

PALETTES: dict[ThemeMode, Palette] = {"light": LIGHT, "dark": DARK}


def palette_for(mode: str) -> Palette:
    """Return the palette named *mode*, or raise for an unknown name."""

    if mode not in PALETTES:
        raise ValueError(f"theme must be one of {', '.join(MODES)}")
    return PALETTES[mode]  # type: ignore[index]


def other_mode(mode: ThemeMode) -> ThemeMode:
    return "dark" if mode == "light" else "light"


def _first_available(candidates: tuple[str, ...], root: tk.Misc, default: str) -> str:
    available = set(tkfont.families(root))
    return next((name for name in candidates if name in available), default)


def font_family(root: tk.Misc) -> str:
    """The best available interface font on this machine."""

    default = str(tkfont.nametofont("TkDefaultFont").actual("family"))
    return _first_available(FONT_CANDIDATES, root, default)


def mono_family(root: tk.Misc) -> str:
    default = str(tkfont.nametofont("TkFixedFont").actual("family"))
    return _first_available(MONO_CANDIDATES, root, default)


def _set_named_fonts(root: tk.Misc, family: str, mono: str) -> None:
    for name in (
        "TkDefaultFont",
        "TkTextFont",
        "TkMenuFont",
        "TkHeadingFont",
        "TkCaptionFont",
        "TkTooltipFont",
    ):
        tkfont.nametofont(name).configure(family=family, size=10)
    tkfont.nametofont("TkFixedFont").configure(family=mono, size=10)


def apply_theme(root: tk.Misc, mode: str = DEFAULT_MODE) -> Palette:
    """Style every ttk widget class and the Tk option defaults for *mode*.

    Safe to call again with another mode: styles are reconfigured in place,
    so existing ttk widgets change immediately.  Classic Tk widgets (canvas,
    list box) only read option defaults when created; restyle those with
    :func:`style_listbox` and :func:`style_canvas`.
    """

    colors = palette_for(mode)
    family = font_family(root)
    _set_named_fonts(root, family, mono_family(root))
    style = ttk.Style(root)
    if BASE_THEME in style.theme_names():
        style.theme_use(BASE_THEME)
    if isinstance(root, tk.Tk | tk.Toplevel):
        root.configure(background=colors.window)

    style.configure(
        ".",
        background=colors.window,
        foreground=colors.text,
        fieldbackground=colors.field,
        bordercolor=colors.border,
        darkcolor=colors.border,
        lightcolor=colors.border,
        troughcolor=colors.surface_alt,
        selectbackground=colors.selection,
        selectforeground=colors.text,
        insertcolor=colors.text,
        focuscolor=colors.accent,
        font=(family, 10),
    )
    style.map(".", foreground=[("disabled", colors.muted)])

    # Surfaces.
    style.configure("TFrame", background=colors.window)
    style.configure("Card.TFrame", background=colors.surface)
    style.configure("Header.TFrame", background=colors.surface)
    style.configure("TLabel", background=colors.window, foreground=colors.text)
    style.configure("Muted.TLabel", foreground=colors.muted)
    style.configure("Warning.TLabel", foreground=colors.warning)
    style.configure("Card.TLabel", background=colors.surface)
    style.configure(
        "Title.TLabel",
        background=colors.surface,
        foreground=colors.text,
        font=(family, 14, "bold"),
    )
    style.configure(
        "Subtitle.TLabel", background=colors.surface, foreground=colors.muted
    )
    style.configure("Section.TLabel", font=(family, 10, "bold"))
    style.configure(
        "Status.TLabel",
        background=colors.surface,
        foreground=colors.muted,
        padding=(10, 5),
    )
    for name, color in (
        ("Idle", colors.muted),
        ("Busy", colors.accent),
        ("Good", colors.success),
        ("Bad", colors.danger),
    ):
        style.configure(
            f"{name}.Pill.TLabel",
            background=colors.surface_alt,
            foreground=color,
            font=(family, 9, "bold"),
            padding=(10, 3),
        )
    style.configure("TSeparator", background=colors.border)
    style.configure(
        "TLabelframe",
        background=colors.window,
        bordercolor=colors.border,
        relief=tk.SOLID,
        borderwidth=1,
        padding=8,
    )
    style.configure(
        "TLabelframe.Label",
        background=colors.window,
        foreground=colors.muted,
        font=(family, 9, "bold"),
    )

    # Buttons: neutral by default, accent for the primary action, danger for
    # stopping work.
    style.configure(
        "TButton",
        background=colors.surface,
        foreground=colors.text,
        bordercolor=colors.border,
        lightcolor=colors.surface,
        darkcolor=colors.surface,
        relief=tk.FLAT,
        borderwidth=1,
        padding=(12, 6),
        focusthickness=1,
    )
    style.map(
        "TButton",
        background=[
            ("disabled", colors.surface_alt),
            ("pressed", colors.surface_alt),
            ("active", colors.surface_alt),
        ],
        lightcolor=[("active", colors.surface_alt)],
        darkcolor=[("active", colors.surface_alt)],
        foreground=[("disabled", colors.muted)],
    )
    for name, base, hover in (
        ("Accent", colors.accent, colors.accent_hover),
        ("Danger", colors.danger, colors.danger_hover),
    ):
        style.configure(
            f"{name}.TButton",
            background=base,
            foreground=colors.accent_text,
            bordercolor=base,
            lightcolor=base,
            darkcolor=base,
            font=(family, 10, "bold"),
        )
        style.map(
            f"{name}.TButton",
            background=[
                ("disabled", colors.surface_alt),
                ("pressed", hover),
                ("active", hover),
            ],
            bordercolor=[("disabled", colors.border), ("active", hover)],
            lightcolor=[("disabled", colors.surface_alt), ("active", hover)],
            darkcolor=[("disabled", colors.surface_alt), ("active", hover)],
            foreground=[("disabled", colors.muted)],
        )
    style.configure(
        "Ghost.TButton",
        background=colors.surface,
        bordercolor=colors.surface,
        lightcolor=colors.surface,
        darkcolor=colors.surface,
        padding=(10, 4),
    )

    # Text fields.
    for widget in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            widget,
            fieldbackground=colors.field,
            foreground=colors.text,
            bordercolor=colors.border,
            lightcolor=colors.field,
            darkcolor=colors.field,
            arrowcolor=colors.muted,
            padding=(6, 4),
        )
        style.map(
            widget,
            bordercolor=[("focus", colors.accent)],
            lightcolor=[("focus", colors.accent)],
            darkcolor=[("focus", colors.accent)],
            fieldbackground=[
                ("readonly", colors.field),
                ("disabled", colors.surface_alt),
            ],
            foreground=[("disabled", colors.muted)],
        )
    style.map(
        "TCombobox",
        background=[("readonly", colors.field), ("active", colors.surface_alt)],
        selectbackground=[("readonly", colors.field)],
        selectforeground=[("readonly", colors.text)],
    )
    # The drop-down list of a combobox is a classic list box.
    root.option_add("*TCombobox*Listbox.background", colors.field)
    root.option_add("*TCombobox*Listbox.foreground", colors.text)
    root.option_add("*TCombobox*Listbox.selectBackground", colors.selection)
    root.option_add("*TCombobox*Listbox.selectForeground", colors.text)
    root.option_add("*TCombobox*Listbox.borderWidth", 0)

    for widget in ("TCheckbutton", "TRadiobutton"):
        style.configure(
            widget,
            background=colors.window,
            foreground=colors.text,
            indicatorbackground=colors.field,
            indicatorforeground=colors.accent_text,
            upperbordercolor=colors.border,
            lowerbordercolor=colors.border,
            padding=(2, 3),
        )
        style.map(
            widget,
            background=[("active", colors.window)],
            indicatorbackground=[
                ("selected", colors.accent),
                ("disabled", colors.surface_alt),
            ],
            upperbordercolor=[("selected", colors.accent)],
            lowerbordercolor=[("selected", colors.accent)],
            foreground=[("disabled", colors.muted)],
        )
    style.configure("Card.TCheckbutton", background=colors.surface)
    style.map("Card.TCheckbutton", background=[("active", colors.surface)])

    # Tabs: flat labels, the selected one on the content surface.
    style.configure(
        "TNotebook",
        background=colors.window,
        bordercolor=colors.border,
        lightcolor=colors.border,
        darkcolor=colors.border,
        tabmargins=(0, 0, 0, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background=colors.surface_alt,
        foreground=colors.muted,
        bordercolor=colors.border,
        lightcolor=colors.surface_alt,
        darkcolor=colors.surface_alt,
        padding=(14, 7),
        font=(family, 10),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", colors.window), ("active", colors.border)],
        lightcolor=[("selected", colors.window), ("active", colors.border)],
        darkcolor=[("selected", colors.window), ("active", colors.border)],
        foreground=[("selected", colors.accent), ("active", colors.text)],
        padding=[("selected", (14, 7))],
    )
    # Pages of a notebook sit on the content surface.
    style.configure("Page.TFrame", background=colors.surface)

    style.configure(
        "Treeview",
        background=colors.field,
        fieldbackground=colors.field,
        foreground=colors.text,
        bordercolor=colors.border,
        lightcolor=colors.border,
        darkcolor=colors.border,
        rowheight=26,
    )
    style.map(
        "Treeview",
        background=[("selected", colors.selection)],
        foreground=[("selected", colors.text)],
    )
    style.configure(
        "Treeview.Heading",
        background=colors.surface_alt,
        foreground=colors.muted,
        bordercolor=colors.border,
        lightcolor=colors.surface_alt,
        darkcolor=colors.surface_alt,
        relief=tk.FLAT,
        font=(family, 9, "bold"),
        padding=(6, 4),
    )
    style.map("Treeview.Heading", background=[("active", colors.border)])

    style.configure(
        "TProgressbar",
        background=colors.accent,
        troughcolor=colors.surface_alt,
        bordercolor=colors.surface_alt,
        lightcolor=colors.accent,
        darkcolor=colors.accent,
        thickness=8,
    )
    for orientation in ("Vertical", "Horizontal"):
        style.configure(
            f"{orientation}.TScrollbar",
            background=colors.border,
            troughcolor=colors.window,
            bordercolor=colors.window,
            lightcolor=colors.border,
            darkcolor=colors.border,
            arrowcolor=colors.muted,
            relief=tk.FLAT,
            arrowsize=12,
        )
        style.map(
            f"{orientation}.TScrollbar",
            background=[("active", colors.muted)],
        )
    return colors


def style_listbox(widget: tk.Listbox, colors: Palette) -> None:
    """Colour a classic list box to match the themed entry fields."""

    widget.configure(
        background=colors.field,
        foreground=colors.text,
        selectbackground=colors.selection,
        selectforeground=colors.text,
        highlightthickness=1,
        highlightbackground=colors.border,
        highlightcolor=colors.accent,
        borderwidth=0,
        relief=tk.FLAT,
        activestyle="none",
    )


def style_canvas(widget: tk.Canvas, colors: Palette) -> None:
    widget.configure(background=colors.window, highlightthickness=0)


def style_figure(view: Any, colors: Palette) -> None:
    """Recolour a :class:`TopDownView` figure's chrome for the palette.

    Only the frame, labels, grid, legend, and readout box change.  The
    drawing of the vehicle, dock, route, and obstacles keeps its own colours,
    which carry meaning.
    """

    figure, axes = view.figure, view.axes
    figure.set_facecolor(colors.plot)
    service_center = bool(getattr(view, "_service_center", False))
    if not service_center:
        # The service yard paints its own ground; leave that alone.
        axes.set_facecolor(colors.plot)
    for spine in axes.spines.values():
        spine.set_color(colors.border)
    axes.tick_params(colors=colors.muted, which="both")
    axes.xaxis.label.set_color(colors.muted)
    axes.yaxis.label.set_color(colors.muted)
    axes.title.set_color(colors.text)
    axes.title.set_fontsize(11)
    axes.grid(True, color=colors.plot_grid, linewidth=0.5, alpha=0.6)
    readout = getattr(view, "_readout", None)
    if readout is not None:
        readout.set_color(colors.text)
        box = readout.get_bbox_patch()
        if box is not None:
            box.set_facecolor(colors.surface_alt)
            box.set_alpha(0.9)
    legend = axes.get_legend()
    if legend is not None:
        legend.get_frame().set_facecolor(colors.surface_alt)
        legend.get_frame().set_edgecolor(colors.border)
        for text in legend.get_texts():
            text.set_color(colors.text)
