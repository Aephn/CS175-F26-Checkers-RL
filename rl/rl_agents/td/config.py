"""Training and agent configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    """Defaults locked from the TD(lambda) design."""

    episode_cap: int = 10_000
    milestones: tuple[int, ...] = (1000, 2000, 5000)
    alpha: float = 0.01
    lambda_: float = 0.7
    gamma: float = 1.0
    depth: int = 3
    seed: int = 0
    max_plies: int = 200
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints/td_lambda"))
    weight_init_scale: float = 0.01

    def __post_init__(self) -> None:
        if type(self.episode_cap) is not int or self.episode_cap < 1:
            raise ValueError("episode_cap must be a positive integer")
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if type(self.max_plies) is not int or self.max_plies < 1:
            raise ValueError("max_plies must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.alpha < 0 or self.lambda_ < 0 or self.gamma < 0:
            raise ValueError("alpha, lambda_, and gamma must be non-negative")
        for milestone in self.milestones:
            if type(milestone) is not int or milestone < 1:
                raise ValueError("milestones must be positive integers")
