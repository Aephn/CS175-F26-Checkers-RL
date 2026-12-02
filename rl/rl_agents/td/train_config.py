"""Training-run hyperparameters for the TD(lambda) self-play loop.

This file is the source of truth for a train job: episode cap, milestone save
points, learning rates (alpha, lambda, gamma), search depth, RNG seed, ply
cap, checkpoint directory, and weight-init scale. ``TrainConfig`` packages
those values for ``train.py``.

Defaults here are what a full training run uses unless a script or CLI
overrides them. Constructor defaults on ``TDAgent`` are only fallbacks for
hand-built agents outside this config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

"""DEFAULT TRAINING HYPERPARAMETERS"""
EPISODE_CAP = 12_000
MILESTONES = (1000, 2000, 5000, 10000)
ALPHA = 0.01
LAMBDA_ = 0.7
GAMMA = 1.0
DEPTH = 3
SEED = 0
MAX_PLIES = 200
CHECKPOINT_DIR = Path("checkpoints/td_lambda")
WEIGHT_INIT_SCALE = 0.01
"""END TRAINING HYPERPARAMETERS"""


@dataclass(frozen=True)
class TrainConfig:
    """Defaults locked from the TD(lambda) design."""

    episode_cap: int = EPISODE_CAP
    milestones: tuple[int, ...] = MILESTONES
    alpha: float = ALPHA
    lambda_: float = LAMBDA_
    gamma: float = GAMMA
    depth: int = DEPTH
    seed: int = SEED
    max_plies: int = MAX_PLIES
    checkpoint_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR)
    weight_init_scale: float = WEIGHT_INIT_SCALE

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
