"""Dry checks for the compact PPO speed study; no PPO training is run."""

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from trailer_docking.training.speed_ablation import (
    ARMS,
    DEFAULT,
    REVERSE_CONFIG,
    SINGLE_CONFIG,
    MixedRouteEnv,
    SpeedAblationEnv,
    evaluate,
    prepare,
    save_curves,
    save_heldout_chart,
    summarize,
    training_curves,
)


@pytest.mark.parametrize("route", ["straight", "arc30"])
@pytest.mark.parametrize("arm", ["signed_speed", "variable_reverse"])
def test_speed_arm_matches_fixed_arm_under_identical_commands(
    route: str, arm: str
) -> None:
    _, _, shaping, routes, episodes = prepare(DEFAULT)
    fixed, signed = (
        SpeedAblationEnv(routes[route], selection, shaping, 4)
        for selection in ("fixed_reverse", arm)
    )
    try:
        opts = {"resolved_episode": episodes[route][0]}
        a, _ = fixed.reset(options=opts)
        b, _ = signed.reset(options=opts)
        np.testing.assert_array_equal(a, b)
        for _ in range(4):
            left = fixed.step(np.array([0.1], dtype=np.float32))
            right = signed.step(np.array([0.1, -1], dtype=np.float32))
            np.testing.assert_array_equal(left[0], right[0])
            assert left[1:4] == right[1:4]
            assert left[4]["reward_terms"] == right[4]["reward_terms"]
        assert left[3]
        assert left[4]["study_metrics"] == right[4]["study_metrics"]
        assert left[4]["reward_terms"]["dock_proximity"] == 0.0
    finally:
        fixed.close()
        signed.close()


def test_untrained_policy_evaluation_and_plot_export(tmp_path: Path) -> None:
    _, _, shaping, routes, episodes = prepare(DEFAULT)
    rows = []
    for arm in ARMS:
        env = SpeedAblationEnv(routes["straight"], arm, shaping, 4)
        try:
            model = PPO("MlpPolicy", env, seed=0, n_steps=8, batch_size=4, device="cpu")
            (result,) = evaluate(model, env, episodes["straight"][:1])
            rows.append({"route": "straight", "arm": arm, "training_seed": 0, **result})
        finally:
            env.close()
    result = summarize(rows)
    assert result["straight"]["discordant_by_training_seed"][0] == {
        "fixed_only": 0,
        "signed_only": 0,
    }
    save_curves(
        [("Fixed reverse", ARMS[0], [{"training_steps": 4, **rows[0]}])],
        tmp_path,
        "dry_check",
        50,
    )
    save_heldout_chart(
        {"straight": result["straight"], "arc30": result["straight"]}, tmp_path
    )
    for stem in ("dry_check", "heldout_success"):
        for suffix in ("png", "svg"):
            assert (tmp_path / f"{stem}.{suffix}").stat().st_size > 0


@pytest.mark.parametrize(
    ("config", "arm"),
    [(SINGLE_CONFIG, "signed_speed"), (REVERSE_CONFIG, "variable_reverse")],
)
def test_single_policy_mixes_routes_and_exports_separate_results(
    tmp_path: Path,
    config: Path,
    arm: str,
) -> None:
    study, _, shaping, routes, episodes = prepare(config)
    assert study["arms"] == [arm]
    assert study["training_seeds"] == [0]
    env = MixedRouteEnv(routes, shaping, 2, arm=arm)
    try:
        model = PPO("MlpPolicy", env, seed=0, n_steps=8, batch_size=4, device="cpu")
        learning_rows = []
        for index, expected in enumerate(("straight", "arc30", "straight")):
            obs, info = env.reset(seed=0 if index == 0 else None)
            assert info["training_route"] == expected
            for _ in range(2):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
            assert terminated or truncated
            assert info["study_metrics"]["training_route"] == expected
            learning_rows.append(info["study_metrics"])
        curves = training_curves("mixed", arm, learning_rows)
        assert [len(rows) for _, _, rows in curves] == [2, 1]
        trials = []
        for name, scenario in routes.items():
            check = SpeedAblationEnv(scenario, arm, shaping, 2)
            try:
                (trial,) = evaluate(model, check, episodes[name][:1])
                if arm == "variable_reverse":
                    assert trial["forward_distance_m"] == trial["forward_segments"] == 0
                trials.append({"route": name, "arm": arm, "training_seed": 0, **trial})
            finally:
                check.close()
        result = summarize(trials, selected_arms=(arm,))
        assert set(result) == {"straight", "arc30"}
        assert all(
            "discordant_by_training_seed" not in cell for cell in result.values()
        )
        save_heldout_chart(result, tmp_path)
        assert (tmp_path / "heldout_success.svg").is_file()
    finally:
        env.close()
