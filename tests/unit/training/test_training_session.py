import csv
import json
import time

import numpy as np
import pytest
import yaml

pytest.importorskip("gymnasium")

from trailer_docking.core.state import VehicleState
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training import (
    TrainingConfig,
    TrainingSession,
    cli,
    load_policy,
    run_docking_test,
)
from trailer_docking.training.environment import ScenarioDockingEnv
from trailer_docking.training.metrics import DIAGNOSTIC_COLUMNS

TINY = {"n_steps": 64, "batch_size": 32, "max_episode_steps": 40}


def test_completed_episode_is_written_before_training_finishes(
    aligned_scenario: Scenario, tmp_path
) -> None:
    session = TrainingSession(aligned_scenario, output_root=tmp_path)
    session._reserve_directories()
    session._initialize_metrics()
    session._record_episode(
        40, {"termination_reason": "time_limit", "is_success": False}, 40, 2.5
    )
    metrics = next(tmp_path.glob("results/*/metrics.csv"))
    with metrics.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["timesteps"] == "40"
    assert rows[0]["outcome"] == "time_limit"


def test_tiny_training_run_writes_the_experiment_package(
    aligned_scenario: Scenario, tmp_path
) -> None:
    pytest.importorskip("stable_baselines3")
    config = TrainingConfig(
        total_timesteps=256, checkpoint_interval=100, purpose="unit test", **TINY
    )
    session = TrainingSession(aligned_scenario, config, output_root=tmp_path)
    session.start()
    with pytest.raises(RuntimeError, match="already started"):
        session.start()
    session.join(120)

    progress = session.progress
    assert progress.error is None
    assert progress.status == "finished"
    assert progress.timesteps == 256
    assert progress.total_timesteps == 256
    assert progress.experiment_id is not None
    assert progress.experiment_id.endswith("_ppo_unit-test")
    assert isinstance(session.spectator_state, VehicleState)

    # 256 steps of 40-step episodes: six complete time-limit truncations.
    history = session.episode_history
    assert progress.episodes == len(history) == 6
    assert [record.index for record in history] == list(range(6))
    assert [record.timesteps for record in history] == [40, 80, 120, 160, 200, 240]
    assert all(
        record.outcome == "time_limit" and record.steps == 40 for record in history
    )
    assert progress.last_outcome == "time_limit"
    assert progress.recent_success_rate == 0.0
    assert progress.recent_mean_return == pytest.approx(
        sum(record.total_reward for record in history) / 6
    )

    results = tmp_path / "results" / progress.experiment_id
    checkpoints = tmp_path / "artifacts" / progress.experiment_id / "checkpoints"
    final = checkpoints / "policy_final.zip"
    assert final.is_file()
    assert progress.checkpoint_path == final
    assert (checkpoints / "policy_100.zip").is_file()
    assert (checkpoints / "policy_200.zip").is_file()

    manifest = yaml.safe_load((results / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == progress.experiment_id
    assert manifest["purpose"] == "unit test"
    assert manifest["status"] == "finished"
    assert manifest["started"] and manifest["finished"]
    assert manifest["scenario"] == aligned_scenario.to_dict()
    assert manifest["scenario_fingerprint"] == aligned_scenario.fingerprint
    assert manifest["config"] == config.to_dict()
    assert manifest["timesteps"] == 256
    assert manifest["episodes"] == 6
    assert set(manifest["versions"]) == {
        "stable_baselines3",
        "gymnasium",
        "torch",
        "numpy",
        "mujoco",
    }
    assert all(manifest["versions"].values())
    assert manifest["checkpoint_path"] == (
        f"artifacts/{progress.experiment_id}/checkpoints/policy_final.zip"
    )
    assert "untuned" in manifest["note"]
    assert manifest["simulator_backend"] == "2d"
    assert manifest["mujoco_tuning"] is None
    assert manifest["ppo_hyperparameters"] == {
        "policy": "MlpPolicy",
        "learning_rate": config.learning_rate,
        "learning_rate_final_fraction": 1.0,
        "n_envs": 1,
        "normalize_reward": False,
        "n_steps": config.n_steps,
        "batch_size": config.batch_size,
        "n_epochs": config.n_epochs,
        "gamma": config.gamma,
        "gae_lambda": config.gae_lambda,
        "clip_range": config.clip_range,
        "ent_coef": config.entropy_coefficient,
        "vf_coef": config.value_coefficient,
        "max_grad_norm": config.max_grad_norm,
        "clip_range_vf": config.clip_range_vf,
        "normalize_advantage": config.normalize_advantage,
        "target_kl": config.target_kl,
        "device": config.device,
    }

    with (results / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert list(rows[0]) == [
        "index",
        "timesteps",
        "outcome",
        "success",
        "steps",
        "total_reward",
        *DIAGNOSTIC_COLUMNS,
    ]
    assert rows[-1]["timesteps"] == "240"
    assert float(rows[0]["total_reward"]) == pytest.approx(history[0].total_reward)
    assert float(rows[0]["final_dock_distance_m"]) >= 0.0
    reward_terms = json.loads(rows[0]["reward_terms"])
    assert sum(reward_terms.values()) == pytest.approx(history[0].total_reward)

    policy = load_policy(final)
    tested = run_docking_test(aligned_scenario, policy, max_episode_steps=5)
    assert tested[0].steps == 5
    assert tested[0].diagnostics is not None
    assert sum(tested[0].diagnostics.reward_terms.values()) == pytest.approx(
        tested[0].total_reward
    )
    env = ScenarioDockingEnv(aligned_scenario)
    action = policy(np.zeros(env.observation_space.shape, dtype=np.float32))
    env.close()
    assert action.shape == (1,)
    assert -1.0 <= float(action[0]) <= 1.0

    # The saved policy is usable from the CLI as well.
    path = aligned_scenario.save(tmp_path / "aligned.yaml")
    assert cli.main(["test", "--scenario", str(path), "--policy", str(final)]) == 0


def test_same_minute_runs_get_distinct_experiment_ids(
    aligned_scenario: Scenario, tmp_path, monkeypatch
) -> None:
    pytest.importorskip("stable_baselines3")
    from trailer_docking.training import session as session_module

    monkeypatch.setattr(
        session_module, "new_experiment_id", lambda purpose: "20260101-0000_ppo_x"
    )
    config = TrainingConfig(total_timesteps=64, **TINY)
    identifiers = []
    for _ in range(3):
        session = TrainingSession(aligned_scenario, config, output_root=tmp_path)
        session.start()
        session.join(120)
        assert session.progress.status == "finished"
        identifiers.append(session.progress.experiment_id)
    assert identifiers == [
        "20260101-0000_ppo_x",
        "20260101-0000_ppo_x-2",
        "20260101-0000_ppo_x-3",
    ]
    for identifier in identifiers:
        assert (tmp_path / "results" / identifier / "manifest.yaml").is_file()


def test_training_can_warm_start_from_safe_policy_weights(
    aligned_scenario: Scenario, tmp_path
) -> None:
    pytest.importorskip("stable_baselines3")
    config = TrainingConfig(total_timesteps=64, evaluation_episodes=0, **TINY)
    first = TrainingSession(aligned_scenario, config, output_root=tmp_path)
    first.start()
    first.join(120)
    checkpoint = first.progress.checkpoint_path
    assert checkpoint is not None and checkpoint.is_file()

    second = TrainingSession(
        aligned_scenario,
        config,
        output_root=tmp_path,
        initial_policy=checkpoint,
    )
    second.start()
    second.join(120)
    assert second.progress.status == "finished"
    assert second.progress.experiment_id is not None
    manifest = yaml.safe_load(
        (
            tmp_path / "results" / second.progress.experiment_id / "manifest.yaml"
        ).read_text(encoding="utf-8")
    )
    assert manifest["initial_policy_path"] == checkpoint.as_posix()
    assert manifest["initial_policy_sha256"]
    assert manifest["warm_start_resets_optimizer_and_schedules"] is True


def test_stop_ends_a_long_run_promptly(aligned_scenario: Scenario, tmp_path) -> None:
    pytest.importorskip("stable_baselines3")
    config = TrainingConfig(total_timesteps=1_000_000, **TINY)
    session = TrainingSession(aligned_scenario, config, output_root=tmp_path)
    session.start()
    deadline = time.monotonic() + 60
    while session.progress.timesteps < 70 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.progress.status == "running"

    requested = time.monotonic()
    session.stop()
    assert session.progress.status in ("stopping", "stopped")
    session.join(30)
    assert time.monotonic() - requested < 10

    progress = session.progress
    assert progress.status == "stopped"
    assert progress.error is None
    assert 70 <= progress.timesteps < 1_000_000
    # At least one PPO update ran, so the partial policy is kept.
    assert progress.checkpoint_path is not None
    assert progress.checkpoint_path.name == "policy_final.zip"
    assert progress.checkpoint_path.is_file()
    assert progress.experiment_id is not None
    results = tmp_path / "results" / progress.experiment_id
    manifest = yaml.safe_load((results / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["status"] == "stopped"
    assert (results / "metrics.csv").is_file()
    session.stop()  # safe after the run ended
    assert session.progress.status == "stopped"


def test_failing_environment_factory_reports_failure(
    aligned_scenario: Scenario, tmp_path
) -> None:
    pytest.importorskip("stable_baselines3")

    def broken_factory(scenario, **options):
        raise RuntimeError("simulator exploded")

    session = TrainingSession(
        aligned_scenario,
        TrainingConfig(total_timesteps=64, **TINY),
        output_root=tmp_path,
        environment_factory=broken_factory,
    )
    session.start()
    session.join(60)
    progress = session.progress
    assert progress.status == "failed"
    assert progress.error == "simulator exploded"
    assert progress.checkpoint_path is None
    assert session.spectator_state is None
    assert progress.experiment_id is not None

    # A failed run is preserved, with zero episodes, rather than discarded.
    results = tmp_path / "results" / progress.experiment_id
    manifest = yaml.safe_load((results / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["error"] == "simulator exploded"
    assert manifest["episodes"] == 0
    assert (results / "metrics.csv").read_text(encoding="utf-8").splitlines() == [
        ",".join(
            (
                "index",
                "timesteps",
                "outcome",
                "success",
                "steps",
                "total_reward",
                *DIAGNOSTIC_COLUMNS,
            )
        )
    ]


def test_parallel_normalized_decayed_run_reports_task_rewards(
    aligned_scenario: Scenario, tmp_path
) -> None:
    pytest.importorskip("stable_baselines3")
    from trailer_docking.training.session import _linear_rate

    assert _linear_rate(1e-3, 1e-4, 1.0) == pytest.approx(1e-3)
    assert _linear_rate(1e-3, 1e-4, 0.0) == pytest.approx(1e-4)

    plain = TrainingSession(
        aligned_scenario,
        TrainingConfig(total_timesteps=128, purpose="plain", **TINY),
        output_root=tmp_path,
    )
    plain.start()
    plain.join(120)
    config = TrainingConfig(
        total_timesteps=256,
        purpose="parallel",
        n_envs=2,
        normalize_reward=True,
        learning_rate_final_fraction=0.1,
        **TINY,
    )
    session = TrainingSession(aligned_scenario, config, output_root=tmp_path)
    session.start()
    session.join(120)

    progress = session.progress
    assert progress.error is None
    assert progress.status == "finished"
    # Two copies of 40-step episodes over 128 steps each: three episodes apiece.
    history = session.episode_history
    assert len(history) == 6
    assert all(record.steps == 40 for record in history)
    # Reported returns are the task's own, on the scale of an ordinary run,
    # not the normalized values the optimizer is given.
    reference = abs(plain.episode_history[0].total_reward)
    assert reference > 0.0
    assert all(
        0.2 * reference < abs(record.total_reward) < 5.0 * reference
        for record in history
    )
    results = tmp_path / "results" / progress.experiment_id
    manifest = yaml.safe_load((results / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["ppo_hyperparameters"]["n_envs"] == 2
    assert manifest["ppo_hyperparameters"]["normalize_reward"] is True
    assert manifest["ppo_hyperparameters"]["learning_rate_final_fraction"] == 0.1
    policy = load_policy(progress.checkpoint_path)
    assert run_docking_test(aligned_scenario, policy, episodes=1, max_episode_steps=20)
