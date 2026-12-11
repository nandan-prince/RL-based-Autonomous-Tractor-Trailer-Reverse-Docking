"""Background PPO training session with live, thread-safe progress.

A :class:`TrainingSession` trains one policy on one scenario in a daemon
thread so a UI (or the CLI) can poll :attr:`TrainingSession.progress`, watch
the vehicle through :attr:`TrainingSession.spectator_state` and request a
graceful stop.  Outputs follow the experiment layout of ``AGENTS.md`` 6.1::

    <output_root>/results/<experiment_id>/manifest.yaml
    <output_root>/results/<experiment_id>/metrics.csv
    <output_root>/artifacts/<experiment_id>/checkpoints/policy_<timesteps>.zip
    <output_root>/artifacts/<experiment_id>/checkpoints/policy_final.zip

Stable-Baselines3, PyTorch and Gymnasium are imported inside the training
thread, so importing this module and constructing a session need none of them.
"""

from __future__ import annotations

import csv
import platform
import re
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass, fields
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib import metadata
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from trailer_docking.core.state import Point2D, VehicleState
from trailer_docking.evaluation.scenarios import Scenario
from trailer_docking.training.config import TrainingConfig
from trailer_docking.training.metrics import DIAGNOSTIC_COLUMNS, EpisodeDiagnostics

if TYPE_CHECKING:
    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.callbacks import BaseCallback

    from trailer_docking.training.environment import EnvironmentFactory

RECENT_EPISODES = 50
METHOD = "ppo"
FINAL_POLICY_NAME = "policy_final.zip"
VERSIONED_PACKAGES = ("stable_baselines3", "gymnasium", "torch", "numpy", "mujoco")
REWARD_NOTE = (
    "Pipeline run on the Gymnasium docking task. The reward weights and start "
    "distribution are untuned, config.max_episode_steps overrides the task "
    "step limit, and 3D episode events are not validated against 2D. Do not "
    "interpret returns or success rates from this run as research results "
    "unless it is registered as an experiment."
)

STATUS_IDLE = "idle"
STATUS_RUNNING = "running"
STATUS_STOPPING = "stopping"
STATUS_FINISHED = "finished"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """One finished training episode; also one row of ``metrics.csv``."""

    index: int
    timesteps: int
    outcome: str
    success: bool
    steps: int
    total_reward: float
    diagnostics: EpisodeDiagnostics | None = None


EPISODE_COLUMNS = tuple(
    item.name for item in fields(EpisodeRecord) if item.name != "diagnostics"
)


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    """Immutable snapshot of a training session.

    ``status`` is one of ``"idle"``, ``"running"``, ``"stopping"``,
    ``"finished"``, ``"stopped"`` or ``"failed"``.  The ``recent_*`` values
    cover the last 50 episodes and are ``None`` before the first one ends.
    ``run``, ``runs``, ``phase`` and ``bundle_path`` are filled by a
    :class:`~trailer_docking.training.campaign.TrainingCampaign`.
    """

    status: str
    timesteps: int
    total_timesteps: int
    episodes: int
    recent_success_rate: float | None
    recent_mean_return: float | None
    last_outcome: str | None
    error: str | None
    experiment_id: str | None
    checkpoint_path: Path | None
    run: int = 1
    runs: int = 1
    phase: str = ""
    bundle_path: Path | None = None


def new_experiment_id(
    purpose: str, now: datetime | None = None, method: str = METHOD
) -> str:
    """Return ``YYYYMMDD-HHMM_<method>_<purpose-slug>`` for a new run."""

    slug = re.sub(r"[^a-z0-9]+", "-", purpose.lower()).strip("-") or "run"
    moment = now if now is not None else datetime.now()
    return f"{moment:%Y%m%d-%H%M}_{method}_{slug}"


def file_sha256(path: Path | None) -> str | None:
    """Checksum of an output file, or ``None`` when it does not exist."""

    if path is None or not path.is_file():
        return None
    return sha256(path.read_bytes()).hexdigest()


def runtime_summary() -> dict[str, Any]:
    """Interpreter, machine, and command line of the current process."""

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "command": list(sys.argv),
    }


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in VERSIONED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_revision() -> dict[str, Any]:
    """Best-effort commit and dirty flag of the checkout providing this code."""

    def git(*arguments: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *arguments],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    revision: dict[str, Any] = {
        "commit": commit,
        "dirty": None if status is None else bool(status),
    }
    if status:
        # The commit alone does not identify uncommitted code; this hash of
        # the tracked changes at least tells two dirty states apart.
        patch = git("diff", "HEAD")
        revision["diff_sha256"] = (
            None if patch is None else sha256(patch.encode("utf-8")).hexdigest()
        )
    return revision


def _linear_rate(initial: float, final: float, remaining: float) -> float:
    """Learning rate with the given fraction of the training budget left."""

    return final + (initial - final) * remaining


def _schedule_value(schedule: Any) -> float:
    """Initial value of an SB3 schedule, which may be a number or a callable."""

    return float(schedule(1.0) if callable(schedule) else schedule)


def _mujoco_tuning(backend: str) -> dict[str, Any] | None:
    """Resolved MuJoCo-only tuning, which no YAML fingerprint covers."""

    if backend != "3d":
        return None
    from dataclasses import asdict

    from trailer_docking.simulators.mujoco.builder import MujocoTuning

    return asdict(MujocoTuning())


class TrainingSession:
    """Train PPO on one scenario in a background thread."""

    def __init__(
        self,
        scenario: Scenario,
        config: TrainingConfig | None = None,
        *,
        output_root: str | Path = ".",
        environment_factory: EnvironmentFactory | None = None,
        live_3d: bool = False,
        campaign_id: str | None = None,
        initial_policy: str | Path | None = None,
    ) -> None:
        self.scenario = scenario
        self.config = config if config is not None else TrainingConfig()
        self.output_root = Path(output_root)
        self._environment_factory = environment_factory
        # Render the 3D scene while training so a view can show it.
        self._live_3d = live_3d and self.config.backend == "3d"
        self._spectator_frame: Any = None
        # The campaign this run belongs to, recorded in its manifest.
        self._campaign_id = campaign_id
        self._initial_policy = None if initial_policy is None else Path(initial_policy)
        self._hyperparameters: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = STATUS_IDLE
        self._timesteps = 0
        self._error: str | None = None
        self._experiment_id: str | None = None
        self._checkpoint_path: Path | None = None
        self._spectator_state: VehicleState | None = None
        self._spectator_route: tuple[Point2D, ...] | None = None
        self._spectator_obstacles: tuple[Any, ...] | None = None
        self._history: list[EpisodeRecord] = []
        self._recent: deque[EpisodeRecord] = deque(maxlen=RECENT_EPISODES)
        self._stopped_early = False
        self._started_at: str | None = None
        self._results_dir: Path | None = None
        self._checkpoint_dir: Path | None = None

    # ---------------------------------------------------------- public API

    def start(self) -> None:
        """Start training in a daemon thread; a session runs at most once."""

        with self._lock:
            if self._thread is not None:
                raise RuntimeError("training session was already started")
            self._status = (
                STATUS_STOPPING if self._stop_requested.is_set() else STATUS_RUNNING
            )
            self._thread = threading.Thread(
                target=self._run, name="trailer-docking-training", daemon=True
            )
            thread = self._thread
        thread.start()

    def stop(self) -> None:
        """Request a graceful stop and return immediately."""

        with self._lock:
            self._stop_requested.set()
            if self._status == STATUS_RUNNING:
                self._status = STATUS_STOPPING

    def join(self, timeout: float | None = None) -> None:
        """Wait for the training thread; a no-op before :meth:`start`."""

        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    @property
    def progress(self) -> TrainingProgress:
        """Thread-safe snapshot of the session."""

        with self._lock:
            recent = tuple(self._recent)
            success_rate: float | None = None
            mean_return: float | None = None
            if recent:
                success_rate = sum(1 for r in recent if r.success) / len(recent)
                mean_return = sum(r.total_reward for r in recent) / len(recent)
            return TrainingProgress(
                status=self._status,
                timesteps=self._timesteps,
                total_timesteps=self.config.total_timesteps,
                episodes=len(self._history),
                recent_success_rate=success_rate,
                recent_mean_return=mean_return,
                last_outcome=recent[-1].outcome if recent else None,
                error=self._error,
                experiment_id=self._experiment_id,
                checkpoint_path=self._checkpoint_path,
            )

    @property
    def spectator_route(self) -> tuple[Point2D, ...] | None:
        """Reference route of the training episode in progress, if any."""

        with self._lock:
            return self._spectator_route

    @property
    def spectator_obstacles(self) -> tuple[Any, ...] | None:
        """Obstacles of the training episode in progress, if reported."""

        with self._lock:
            return self._spectator_obstacles

    @property
    def spectator_state(self) -> VehicleState | None:
        """Latest vehicle state seen by the training environment."""

        with self._lock:
            return self._spectator_state

    @property
    def spectator_frame(self) -> Any:
        """Latest rendered 3D image, when the session was started with one."""

        with self._lock:
            return self._spectator_frame

    @property
    def episode_history(self) -> tuple[EpisodeRecord, ...]:
        """Every finished training episode so far, oldest first."""

        with self._lock:
            return tuple(self._history)

    # ------------------------------------------- training-thread callbacks

    def _on_state(self, state: VehicleState) -> None:
        with self._lock:
            self._spectator_state = state

    def _on_route(self, route: Any) -> None:
        with self._lock:
            self._spectator_route = tuple(route.points)

    def _on_obstacles(self, obstacles: tuple[Any, ...]) -> None:
        with self._lock:
            self._spectator_obstacles = obstacles

    def _on_frame(self, frame: Any) -> None:
        with self._lock:
            self._spectator_frame = frame

    def _set_timesteps(self, timesteps: int) -> None:
        with self._lock:
            self._timesteps = timesteps

    def _record_episode(
        self, timesteps: int, info: dict[str, Any], steps: int, total_reward: float
    ) -> None:
        from trailer_docking.training.environment import episode_outcome

        with self._lock:
            record = EpisodeRecord(
                index=len(self._history),
                timesteps=timesteps,
                outcome=episode_outcome(info),
                success=bool(info.get("is_success", False)),
                steps=steps,
                total_reward=total_reward,
                diagnostics=info.get("episode_diagnostics"),
            )
            assert self._results_dir is not None
            row = {name: getattr(record, name) for name in EPISODE_COLUMNS}
            if record.diagnostics is not None:
                row.update(record.diagnostics.csv_row())
            with (self._results_dir / "metrics.csv").open(
                "a", encoding="utf-8", newline=""
            ) as stream:
                csv.DictWriter(
                    stream, fieldnames=(*EPISODE_COLUMNS, *DIAGNOSTIC_COLUMNS)
                ).writerow(row)
            self._history.append(record)
            self._recent.append(record)

    def _save_policy(self, model: BaseAlgorithm, name: str) -> None:
        assert self._checkpoint_dir is not None
        path = self._checkpoint_dir / name
        model.save(str(path))
        with self._lock:
            self._checkpoint_path = path

    def _make_callback(self) -> BaseCallback:
        from stable_baselines3.common.callbacks import BaseCallback

        session = self
        interval = self.config.checkpoint_interval

        class SessionCallback(BaseCallback):
            """Bridges the SB3 training loop to the session."""

            def __init__(self) -> None:
                super().__init__(verbose=0)
                self._episode_reward = [0.0] * session.config.n_envs
                self._episode_steps = [0] * session.config.n_envs
                self._last_checkpoint = 0

            def _on_step(self) -> bool:
                timesteps = int(self.num_timesteps)
                session._set_timesteps(timesteps)
                # Episodes are reported with the task's own rewards, not
                # the normalized ones the optimizer sees.
                training_env: Any = self.training_env
                rewards = (
                    training_env.get_original_reward()
                    if session.config.normalize_reward
                    else self.locals["rewards"]
                )
                for index in range(session.config.n_envs):
                    self._episode_reward[index] += float(rewards[index])
                    self._episode_steps[index] += 1
                    if bool(self.locals["dones"][index]):
                        session._record_episode(
                            timesteps,
                            self.locals["infos"][index],
                            self._episode_steps[index],
                            self._episode_reward[index],
                        )
                        self._episode_reward[index] = 0.0
                        self._episode_steps[index] = 0
                if timesteps - self._last_checkpoint >= interval:
                    self._last_checkpoint = timesteps
                    session._save_policy(self.model, f"policy_{timesteps}.zip")
                if session._stop_requested.is_set():
                    session._stopped_early = True
                    return False
                return True

        return SessionCallback()

    # ------------------------------------------------------ output on disk

    def _reserve_directories(self) -> None:
        """Claim an unused experiment ID; never reuse a results directory."""

        base = new_experiment_id(self.config.purpose)
        for attempt in count(1):
            experiment_id = base if attempt == 1 else f"{base}-{attempt}"
            results = self.output_root / "results" / experiment_id
            artifacts = self.output_root / "artifacts" / experiment_id
            if results.exists() or artifacts.exists():
                continue
            results.parent.mkdir(parents=True, exist_ok=True)
            try:
                results.mkdir()
            except FileExistsError:
                continue
            checkpoints = artifacts / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            self._results_dir = results
            self._checkpoint_dir = checkpoints
            with self._lock:
                self._experiment_id = experiment_id
            return

    def _relative(self, path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            return path.relative_to(self.output_root).as_posix()
        except ValueError:
            return path.as_posix()

    def _write_manifest(self, status: str, error: str | None, finished: bool) -> None:
        assert self._results_dir is not None
        with self._lock:
            timesteps = self._timesteps
            episodes = len(self._history)
            checkpoint = self._checkpoint_path
            experiment_id = self._experiment_id
        manifest: dict[str, Any] = {
            "experiment_id": experiment_id,
            "campaign_id": self._campaign_id,
            "purpose": self.config.purpose,
            "method": METHOD,
            "status": status,
            "error": error,
            "started": self._started_at,
            "finished": _timestamp() if finished else None,
            "scenario": self.scenario.to_dict(),
            "scenario_fingerprint": self.scenario.fingerprint,
            "simulator_backend": self.config.backend,
            "mujoco_tuning": _mujoco_tuning(self.config.backend),
            "config": self.config.to_dict(),
            "timesteps": timesteps,
            "episodes": episodes,
            "ppo_hyperparameters": self._hyperparameters,
            "versions": _package_versions(),
            "runtime": runtime_summary(),
            "git": _git_revision(),
            "checkpoint_path": self._relative(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint) if finished else None,
            "checkpoint_dir": self._relative(self._checkpoint_dir),
            "initial_policy_path": (
                None
                if self._initial_policy is None
                else self._initial_policy.as_posix()
            ),
            "initial_policy_sha256": file_sha256(self._initial_policy),
            "warm_start_resets_optimizer_and_schedules": (
                self._initial_policy is not None
            ),
            "metrics_path": "metrics.csv",
            "note": REWARD_NOTE,
        }
        (self._results_dir / "manifest.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )

    def _initialize_metrics(self) -> None:
        assert self._results_dir is not None
        with (self._results_dir / "metrics.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            csv.writer(stream).writerow((*EPISODE_COLUMNS, *DIAGNOSTIC_COLUMNS))

    # ------------------------------------------------------- thread target

    def _run(self) -> None:
        status = STATUS_FAILED
        error: str | None = None
        model: BaseAlgorithm | None = None
        env: Any = None
        try:
            self._started_at = _timestamp()
            self._reserve_directories()
            self._initialize_metrics()
            self._write_manifest(STATUS_RUNNING, None, finished=False)

            from stable_baselines3 import PPO

            from trailer_docking.training.environment import ScenarioDockingEnv

            factory = self._environment_factory or ScenarioDockingEnv

            def make(index: int = 0) -> Any:
                # Only the first copy feeds the live views.
                first = index == 0
                return factory(
                    self.scenario,
                    max_episode_steps=self.config.max_episode_steps,
                    backend=self.config.backend,
                    on_state=self._on_state if first else None,
                    on_route=self._on_route if first else None,
                    on_frame=self._on_frame if first and self._live_3d else None,
                    # Only the built-in environment is known to report the
                    # obstacles of each episode.
                    **(
                        {"on_obstacles": self._on_obstacles}
                        if first and factory is ScenarioDockingEnv
                        else {}
                    ),
                )

            if self.config.n_envs == 1 and not self.config.normalize_reward:
                env = make()
            else:
                from stable_baselines3.common.vec_env import (
                    DummyVecEnv,
                    VecNormalize,
                )

                env = DummyVecEnv(
                    [partial(make, index) for index in range(self.config.n_envs)]
                )
                if self.config.normalize_reward:
                    env = VecNormalize(
                        env,
                        norm_obs=False,
                        norm_reward=True,
                        gamma=self.config.gamma,
                    )
            initial_rate = self.config.learning_rate
            final_rate = initial_rate * self.config.learning_rate_final_fraction
            learning_rate: Any = initial_rate
            if final_rate != initial_rate:
                # SB3 passes the fraction of the budget still remaining.
                learning_rate = partial(_linear_rate, initial_rate, final_rate)
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=learning_rate,
                n_steps=self.config.n_steps,
                batch_size=self.config.batch_size,
                n_epochs=self.config.n_epochs,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
                clip_range=self.config.clip_range,
                clip_range_vf=self.config.clip_range_vf,
                normalize_advantage=self.config.normalize_advantage,
                ent_coef=self.config.entropy_coefficient,
                vf_coef=self.config.value_coefficient,
                max_grad_norm=self.config.max_grad_norm,
                target_kl=self.config.target_kl,
                seed=self.config.seed,
                device=self.config.device,
                verbose=0,
            )
            if self._initial_policy is not None:
                from trailer_docking.training.evaluate import _policy_weights

                if not self._initial_policy.is_file():
                    raise FileNotFoundError(
                        f"initial policy not found: {self._initial_policy}"
                    )
                model.policy.load_state_dict(
                    _policy_weights(self._initial_policy.read_bytes())
                )
            self._hyperparameters = {
                "policy": "MlpPolicy",
                "learning_rate": self.config.learning_rate,
                "learning_rate_final_fraction": (
                    self.config.learning_rate_final_fraction
                ),
                "n_envs": model.n_envs,
                "normalize_reward": self.config.normalize_reward,
                "n_steps": model.n_steps,
                "batch_size": model.batch_size,
                "n_epochs": model.n_epochs,
                "gamma": model.gamma,
                "gae_lambda": model.gae_lambda,
                "clip_range": _schedule_value(model.clip_range),
                "ent_coef": model.ent_coef,
                "vf_coef": model.vf_coef,
                "max_grad_norm": model.max_grad_norm,
                "clip_range_vf": (
                    None
                    if model.clip_range_vf is None
                    else _schedule_value(model.clip_range_vf)
                ),
                "normalize_advantage": model.normalize_advantage,
                "target_kl": model.target_kl,
                "device": str(model.device),
            }
            model.learn(
                total_timesteps=self.config.total_timesteps,
                callback=self._make_callback(),
            )
            status = STATUS_STOPPED if self._stopped_early else STATUS_FINISHED
        except BaseException as exc:
            # Nothing may escape a worker thread: a status left at "running"
            # would make every caller that waits on it wait forever.
            error = str(exc) or type(exc).__name__

        # Finalize: keep whatever was learned and always leave a manifest.
        try:
            if model is not None and (
                status == STATUS_FINISHED or getattr(model, "_n_updates", 0) > 0
            ):
                self._save_policy(model, FINAL_POLICY_NAME)
        except Exception as exc:
            status = STATUS_FAILED
            error = error or f"could not save the final policy: {exc}"
        try:
            if env is not None:
                env.close()
        except Exception as exc:
            error = error or f"could not close the environment: {exc}"
        try:
            if self._results_dir is not None:
                self._write_manifest(status, error, finished=True)
        except Exception as exc:
            status = STATUS_FAILED
            error = error or f"could not write results: {exc}"
        with self._lock:
            self._error = error
            self._status = status
