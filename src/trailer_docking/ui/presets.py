"""Named training set-ups that outlive the window.

A :class:`Preset` is everything the training and evaluation forms hold: the
scenario, the run settings (including the training seed), the PPO
settings, the reward coefficients shown on the Rewards tab, and the evaluation
episode count and seed.  Values are stored as the text shown in the form, so
loading a preset reproduces the form exactly and the form's own validation
still applies when a run is started.

Presets are YAML files.  Those shipped with the repository live in
``configs/training/presets``; that is also where the window saves new ones, so
a preset can be committed and shared.  The window additionally writes the form
it was closed with to a per-user file and restores it at the next start.

A preset records inputs only.  It is not evidence that the settings work.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from trailer_docking.core.obstacles import Obstacle

PRESET_FORMAT = "trailer-docking-training-preset"
PRESET_VERSION = 1
PRESET_SUFFIX = ".yaml"
STATE_DIRECTORY_ENVIRONMENT = "TRAILER_DOCKING_STATE_DIR"
"""Overrides the per-user directory that holds the last session."""
LAST_SESSION_NAME = "last_session.yaml"

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PRESET_DIRECTORY = REPOSITORY_ROOT / "configs" / "training" / "presets"
MODEL_DIRECTORY = REPOSITORY_ROOT / "models"
"""Policy bundles shipped with the repository."""

LAYOUT_FORMAT = "trailer-docking-obstacle-layouts"
LAYOUT_VERSION = 1
LAYOUT_FILE = REPOSITORY_ROOT / "configs" / "obstacles" / "yard_layouts_v1.yaml"

_SECTIONS = ("run", "ppo", "rewards", "evaluation")


class PresetError(ValueError):
    """Raised when a preset file cannot be read, written, or understood."""


def _texts(values: Any, section: str) -> dict[str, str]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise PresetError(f"preset section {section!r} must be a mapping")
    result: dict[str, str] = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise PresetError(f"preset section {section!r} has a non-text key")
        if isinstance(value, bool):
            result[key] = "true" if value else "false"
        elif value is None:
            result[key] = ""
        elif isinstance(value, (str, int, float)):
            result[key] = str(value)
        else:
            raise PresetError(
                f"preset value {section}.{key} must be text, a number, or a flag"
            )
    return result


@dataclass(frozen=True, slots=True)
class Preset:
    """One saved set of training and evaluation inputs."""

    name: str
    scenario: Mapping[str, Any] | None = None
    """The whole scenario as ``Scenario.to_dict()`` writes it, so obstacles
    and edits made in the window are kept."""
    run: Mapping[str, str] = field(default_factory=dict)
    ppo: Mapping[str, str] = field(default_factory=dict)
    rewards: Mapping[str, str] = field(default_factory=dict)
    evaluation: Mapping[str, str] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PresetError("a preset needs a name")
        object.__setattr__(self, "name", self.name.strip())
        if self.scenario is not None and not isinstance(self.scenario, Mapping):
            raise PresetError("preset scenario must be a mapping")
        for section in _SECTIONS:
            object.__setattr__(self, section, _texts(getattr(self, section), section))
        if not isinstance(self.note, str):
            raise PresetError("preset note must be text")

    @property
    def seed(self) -> str:
        """The training seed, as shown in the form; empty when not recorded."""

        return self.run.get("seed", "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PRESET_FORMAT,
            "format_version": PRESET_VERSION,
            "name": self.name,
            "note": self.note,
            "scenario": None if self.scenario is None else dict(self.scenario),
            "run": dict(self.run),
            "ppo": dict(self.ppo),
            "rewards": dict(self.rewards),
            "evaluation": dict(self.evaluation),
        }

    @classmethod
    def from_dict(cls, data: Any) -> Preset:
        if not isinstance(data, Mapping) or data.get("format") != PRESET_FORMAT:
            raise PresetError("not a training preset")
        if data.get("format_version") != PRESET_VERSION:
            raise PresetError(
                f"unsupported preset version {data.get('format_version')!r}"
            )
        unknown = set(data) - {
            "format",
            "format_version",
            "name",
            "note",
            "scenario",
            *_SECTIONS,
        }
        if unknown:
            raise PresetError(f"unknown preset fields: {', '.join(sorted(unknown))}")
        return cls(
            name=data.get("name", ""),
            scenario=data.get("scenario"),
            run=data.get("run") or {},
            ppo=data.get("ppo") or {},
            rewards=data.get("rewards") or {},
            evaluation=data.get("evaluation") or {},
            note=data.get("note") or "",
        )


def file_name(name: str) -> str:
    """A safe file name for a preset called *name*."""

    stem = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not stem:
        raise PresetError("a preset name needs at least one letter or digit")
    return stem + PRESET_SUFFIX


def load_preset(path: str | Path) -> Preset:
    source = Path(path)
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise PresetError(f"cannot read preset {source}: {error}") from error
    try:
        return Preset.from_dict(data)
    except PresetError as error:
        raise PresetError(f"{source}: {error}") from error


def save_preset(
    preset: Preset,
    directory: str | Path = PRESET_DIRECTORY,
    *,
    overwrite: bool = False,
) -> Path:
    """Write *preset* into *directory* and return the file.

    An existing preset of the same name is replaced only with ``overwrite``.
    The file is written beside its destination and then moved into place, so
    an interrupted save leaves the previous file intact.
    """

    target = Path(directory) / file_name(preset.name)
    if target.exists() and not overwrite:
        raise PresetError(f"a preset named {preset.name!r} already exists")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".tmp")
        partial.write_text(
            yaml.safe_dump(preset.to_dict(), sort_keys=False), encoding="utf-8"
        )
        os.replace(partial, target)
    except OSError as error:
        raise PresetError(f"cannot save preset: {error}") from error
    return target


def list_presets(directory: str | Path = PRESET_DIRECTORY) -> dict[str, Path]:
    """Readable presets in *directory* by name, sorted; unreadable files are
    skipped."""

    found: dict[str, Path] = {}
    folder = Path(directory)
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob(f"*{PRESET_SUFFIX}")):
        try:
            found[load_preset(path).name] = path
        except PresetError:
            continue
    return dict(sorted(found.items()))


def state_directory() -> Path:
    """Per-user directory for the last session."""

    override = os.environ.get(STATE_DIRECTORY_ENVIRONMENT)
    return Path(override) if override else Path.home() / ".trailer_docking"


def last_session_path() -> Path:
    return state_directory() / LAST_SESSION_NAME


def save_last_session(preset: Preset, path: str | Path | None = None) -> Path | None:
    """Remember the form for the next start; never raises."""

    target = Path(path) if path is not None else last_session_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".tmp")
        partial.write_text(
            yaml.safe_dump(preset.to_dict(), sort_keys=False), encoding="utf-8"
        )
        os.replace(partial, target)
    except OSError:
        return None
    return target


def load_last_session(path: str | Path | None = None) -> Preset | None:
    """The form of the previous session, or ``None`` if there is none."""

    source = Path(path) if path is not None else last_session_path()
    if not source.is_file():
        return None
    try:
        return load_preset(source)
    except PresetError:
        return None


@dataclass(frozen=True, slots=True)
class ObstacleLayout:
    """A named arrangement of static obstacles."""

    name: str
    obstacles: tuple[Obstacle, ...]
    split: str = ""
    """How a study used the layout (``train`` or ``heldout``); may be empty."""


def load_obstacle_layouts(path: str | Path = LAYOUT_FILE) -> tuple[ObstacleLayout, ...]:
    """Read the named obstacle layouts in *path*; a missing file has none."""

    source = Path(path)
    if not source.is_file():
        return ()
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise PresetError(f"cannot read layouts {source}: {error}") from error
    if not isinstance(data, Mapping) or data.get("format") != LAYOUT_FORMAT:
        raise PresetError(f"{source} is not an obstacle-layout file")
    if data.get("format_version") != LAYOUT_VERSION:
        raise PresetError(f"{source}: unsupported layout version")
    layouts: list[ObstacleLayout] = []
    try:
        for entry in data.get("layouts") or ():
            name = str(entry["name"]).strip()
            if not name or any(layout.name == name for layout in layouts):
                raise ValueError("layout names must be unique and not empty")
            layouts.append(
                ObstacleLayout(
                    name=name,
                    obstacles=tuple(
                        Obstacle.from_dict(item)
                        for item in entry.get("obstacles") or ()
                    ),
                    split=str(entry.get("split") or ""),
                )
            )
    except (KeyError, TypeError, ValueError) as error:
        raise PresetError(f"{source}: invalid layout: {error}") from error
    return tuple(layouts)
