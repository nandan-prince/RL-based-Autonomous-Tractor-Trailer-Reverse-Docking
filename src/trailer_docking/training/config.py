"""Hyperparameters, budget, and repetition settings for PPO training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from trailer_docking.training.methods import validate_method

BACKENDS = ("2d", "3d")
"""``"2d"`` is the kinematic simulator; ``"3d"`` is MuJoCo."""

DEVICES = ("cpu", "auto", "cuda", "mps")
"""Supported Stable-Baselines3/PyTorch device selectors."""


def validate_backend(value: object, name: str = "backend") -> str:
    """Return *value* if it names a simulator backend, else raise."""

    if value not in BACKENDS:
        raise ValueError(f"{name} must be one of {', '.join(BACKENDS)}")
    return str(value)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Everything a training run or campaign needs besides the scenario.

    ``total_timesteps`` is the requested budget of *one* run; PPO collects
    whole rollouts, so a run ends at the first multiple of ``n_steps`` that
    reaches it.  ``purpose`` becomes the short-purpose part of the experiment
    ID.

    A campaign repeats the run ``runs`` times with seeds ``seed``,
    ``seed + 1``, ... on the ``backend`` simulator.  After each run the final
    policy is tested for ``evaluation_episodes`` episodes on every backend in
    ``evaluation_backends``, starting from ``evaluation_seed`` so every run
    faces the same start poses.  Zero evaluation episodes skips the tests.

    ``method`` is ``"ppo"`` or ``"nmpc"``.  NMPC is not trained: a campaign
    with that method skips training and only runs the tests, so the PPO
    hyperparameters and ``runs`` are then unused.

    ``learning_rate_final_fraction`` below 1 decays the learning rate
    linearly to that fraction of ``learning_rate`` over the run.  ``n_envs``
    collects each rollout from that many independent copies of the task, so
    one update sees ``n_steps * n_envs`` samples; copy ``i`` of a run is
    seeded ``seed + i``, so runs meant to be independent need seeds at
    least ``n_envs`` apart.  ``normalize_reward``
    scales training rewards by a running estimate of the return's standard
    deviation; saved policies and reported returns are unaffected.
    """

    total_timesteps: int = 200_000
    seed: int = 0
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float | None = None
    normalize_advantage: bool = True
    entropy_coefficient: float = 0.0
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    learning_rate_final_fraction: float = 1.0
    n_envs: int = 1
    normalize_reward: bool = False
    device: str = "cpu"
    max_episode_steps: int = 900
    checkpoint_interval: int = 20_000
    purpose: str = "docking"
    runs: int = 1
    backend: str = "2d"
    evaluation_episodes: int = 20
    evaluation_backends: tuple[str, ...] = ("2d",)
    evaluation_seed: int = 100_000
    method: str = "ppo"

    def __post_init__(self) -> None:
        validate_method(self.method)
        for name in (
            "total_timesteps",
            "n_steps",
            "n_envs",
            "batch_size",
            "n_epochs",
            "max_episode_steps",
            "checkpoint_interval",
            "runs",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "evaluation_seed", "evaluation_episodes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
        rate = self.learning_rate
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not isfinite(rate)
            or rate <= 0.0
        ):
            raise ValueError("learning_rate must be a positive finite number")
        fraction = self.learning_rate_final_fraction
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not isfinite(fraction)
            or not 0.0 < fraction <= 1.0
        ):
            raise ValueError(
                "learning_rate_final_fraction must be greater than 0 and at most 1"
            )
        if not isinstance(self.normalize_reward, bool):
            raise ValueError("normalize_reward must be a boolean")
        for name in ("gamma", "gae_lambda"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be finite and between 0 and 1")
        for name in ("clip_range", "max_grad_norm"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be a positive finite number")
        for name in ("entropy_coefficient", "value_coefficient"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and not negative")
        for name in ("clip_range_vf", "target_kl"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be None or a positive finite number")
        if not isinstance(self.normalize_advantage, bool):
            raise ValueError("normalize_advantage must be a boolean")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}")
        if not isinstance(self.purpose, str) or not self.purpose.strip():
            raise ValueError("purpose cannot be empty")
        validate_backend(self.backend)
        backends = self.evaluation_backends
        if isinstance(backends, str):
            raise ValueError("evaluation_backends must be a sequence of backends")
        chosen = tuple(
            validate_backend(item, "evaluation_backends") for item in backends
        )
        if len(set(chosen)) != len(chosen):
            raise ValueError("evaluation_backends cannot repeat a backend")
        object.__setattr__(self, "evaluation_backends", chosen)
        if self.evaluation_episodes > 0 and not chosen:
            raise ValueError(
                "evaluation_backends cannot be empty when evaluation_episodes > 0"
            )
        if self.batch_size > self.n_steps * self.n_envs:
            raise ValueError("batch_size cannot exceed n_steps * n_envs")
        if self.method == "nmpc" and self.evaluation_episodes == 0:
            raise ValueError(
                "nmpc is only tested, so evaluation_episodes must be at least 1"
            )
        # Tests must not start from the poses a run trained on first.
        first_test = self.evaluation_seed
        last_test = first_test + self.evaluation_episodes - 1
        if (
            self.method == "ppo"
            and self.evaluation_episodes > 0
            and first_test <= self.seed + self.runs - 1 + self.n_envs - 1
            and self.seed <= last_test
        ):
            raise ValueError(
                "training seeds and evaluation seeds overlap; change seed or"
                " evaluation_seed"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-compatible representation."""

        data = asdict(self)
        data["evaluation_backends"] = list(self.evaluation_backends)
        return data

    @classmethod
    def from_dict(cls, data: Any) -> TrainingConfig:
        """Rebuild a configuration saved by :meth:`to_dict`."""

        if not isinstance(data, dict):
            raise ValueError("training configuration must be a mapping")
        values = dict(data)
        try:
            if "evaluation_backends" in values:
                values["evaluation_backends"] = tuple(values["evaluation_backends"])
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"invalid training configuration: {error}") from error
