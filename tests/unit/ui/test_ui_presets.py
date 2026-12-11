"""Training presets, the remembered session, and named obstacle layouts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.ui.controller import AppController, ParameterError
from trailer_docking.ui.presets import (
    LAYOUT_FILE,
    PRESET_DIRECTORY,
    Preset,
    PresetError,
    file_name,
    list_presets,
    load_last_session,
    load_obstacle_layouts,
    load_preset,
    save_last_session,
    save_preset,
)

ROOT = Path(__file__).resolve().parents[3]
YARD = ROOT / "configs" / "scenarios" / "yard_maneuver_train_c_v1.yaml"


def _preset(name: str = "Yard run") -> Preset:
    return Preset(
        name=name,
        scenario=Scenario().to_dict(),
        run={"seed": 7, "timesteps": "600000", "evaluate_2d": True},
        ppo={"learning_rate": 0.0003, "target_kl": None},
        rewards={"reward_progress": "2"},
        evaluation={"seed": "200000", "episodes": 100},
    )


def test_preset_round_trips_and_keeps_the_seed(tmp_path: Path) -> None:
    preset = _preset()
    # Values are kept as the text a form shows.
    assert preset.seed == "7" and preset.run["evaluate_2d"] == "true"
    assert preset.ppo == {"learning_rate": "0.0003", "target_kl": ""}
    path = save_preset(preset, tmp_path)
    assert path.name == "yard_run.yaml" == file_name(" Yard run ")
    loaded = load_preset(path)
    assert loaded == preset
    assert Scenario.from_dict(dict(loaded.scenario or {})) == Scenario()
    assert list_presets(tmp_path) == {"Yard run": path}

    with pytest.raises(PresetError, match="already exists"):
        save_preset(preset, tmp_path)
    changed = replace(preset, run={"seed": "8"})
    save_preset(changed, tmp_path, overwrite=True)
    assert load_preset(path).seed == "8"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "content",
    [
        "- not a mapping",
        "format: something-else",
        "format: trailer-docking-training-preset\nformat_version: 99\nname: x",
        "format: trailer-docking-training-preset\nformat_version: 1\nname: ''",
        "format: trailer-docking-training-preset\nformat_version: 1\nname: x\nextra: 1",
        "format: trailer-docking-training-preset\nformat_version: 1\nname: x\nrun: 3",
        "format: trailer-docking-training-preset\nformat_version: 1\nname: x\n"
        "run: {seed: [1]}",
        ": : :",
    ],
)
def test_bad_preset_files_are_rejected_and_skipped(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(PresetError):
        load_preset(path)
    assert list_presets(tmp_path) == {}
    assert load_last_session(path) is None


def test_preset_validation_and_missing_places(tmp_path: Path) -> None:
    with pytest.raises(PresetError):
        Preset(name="  ")
    with pytest.raises(PresetError):
        Preset(name="x", scenario="file.yaml")  # type: ignore[arg-type]
    with pytest.raises(PresetError):
        file_name("???")
    with pytest.raises(PresetError):
        load_preset(tmp_path / "missing.yaml")
    assert list_presets(tmp_path / "nowhere") == {}
    assert load_last_session(tmp_path / "nothing.yaml") is None
    assert Preset(name="x").seed == ""


def test_last_session_is_remembered(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TRAILER_DOCKING_STATE_DIR", str(tmp_path / "state"))
    assert load_last_session() is None
    written = save_last_session(_preset("last session"))
    assert written == tmp_path / "state" / "last_session.yaml"
    assert load_last_session() == _preset("last session")
    # A place that cannot be written is reported as None, not an error.
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    assert save_last_session(_preset(), blocker / "inside" / "s.yaml") is None


def test_shipped_presets_load_with_valid_scenarios() -> None:
    for name, path in list_presets(PRESET_DIRECTORY).items():
        preset = load_preset(path)
        assert preset.name == name and preset.seed != ""
        assert preset.scenario is not None
        Scenario.from_dict(dict(preset.scenario)).build()


def test_ten_named_layouts_fit_the_yard_scenario(tmp_path: Path) -> None:
    layouts = load_obstacle_layouts()
    assert LAYOUT_FILE.is_file() and len(layouts) == 10
    assert len({layout.name for layout in layouts}) == 10
    assert {layout.split for layout in layouts} == {"train", "heldout"}
    yard = Scenario.load(YARD)
    held_out = Scenario.load(str(YARD).replace("train", "heldout"))
    controller = AppController(yard, output_root=tmp_path)
    for layout in layouts:
        owner = yard if layout.split == "train" else held_out
        assert layout.obstacles in owner.obstacle_layouts
        # Selecting a layout replaces the per-episode layouts with it.
        controller.set_obstacles(layout.obstacles)
        assert controller.scenario.obstacles == layout.obstacles
        assert controller.scenario.obstacle_layouts == ()
    assert load_obstacle_layouts(tmp_path / "none.yaml") == ()
    for content in (
        "format: other",
        "format: trailer-docking-obstacle-layouts\nformat_version: 2",
        "format: trailer-docking-obstacle-layouts\nformat_version: 1\n"
        "layouts: [{name: a}, {name: a}]",
        "format: trailer-docking-obstacle-layouts\nformat_version: 1\n"
        "layouts: [{name: a, obstacles: [{x: 1}]}]",
    ):
        bad = tmp_path / "layouts.yaml"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(PresetError):
            load_obstacle_layouts(bad)


def test_replace_scenario_validates_before_changing(tmp_path: Path) -> None:
    controller = AppController(Scenario(), output_root=tmp_path)
    yard = Scenario.load(YARD)
    controller.replace_scenario(yard)
    assert controller.scenario == yard
    with pytest.raises(ParameterError):
        controller.replace_scenario(replace(yard, planner="rrt"))
    assert controller.scenario == yard
