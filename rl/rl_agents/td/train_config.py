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

from rl_agents.shared.self_play import BaseTrainConfig

"""DEFAULT TRAINING HYPERPARAMETERS"""
EPISODE_CAP = 12_000
MILESTONES = (1000, 2000, 5000, 10000)
ALPHA = 0.01
LAMBDA_ = 0.7
GAMMA = 1.0
EPSILON = 0.1  # chance of a random legal move per ply during training
DEPTH = 2
SEED = 0  # static for reproducibility
MAX_PLIES = 200
CHECKPOINT_DIR = Path("checkpoints/td_lambda")
WEIGHT_INIT_SCALE = 0.01

### NOTE: USE FOR WR CALCULATION, not IMPLEMENTED
WR_PCT_CALC_GAMES = 100  # number of games to calculate WR percentage

"""END TRAINING HYPERPARAMETERS"""


@dataclass(frozen=True)
class TrainConfig(BaseTrainConfig):
    """Defaults locked from the TD(lambda) design.

    Extends ``BaseTrainConfig`` (episode cap, milestones, gamma, seed, ply cap,
    checkpoint directory) with the TD-specific values.
    """

    episode_cap: int = EPISODE_CAP
    milestones: tuple[int, ...] = MILESTONES
    gamma: float = GAMMA
    seed: int = SEED
    max_plies: int = MAX_PLIES
    checkpoint_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR)
    alpha: float = ALPHA
    lambda_: float = LAMBDA_
    epsilon: float = EPSILON
    depth: int = DEPTH
    weight_init_scale: float = WEIGHT_INIT_SCALE
    resume_from: Path | None = None  # checkpoint dir whose weights to start from

    def __post_init__(self) -> None:
        # Invariant checks to make sure the config is valid
        super().__post_init__()
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if self.alpha < 0 or self.lambda_ < 0 or self.gamma < 0:
            raise ValueError("alpha, lambda_, and gamma must be non-negative")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
