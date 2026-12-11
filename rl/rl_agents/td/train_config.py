"""Hyperparameters for a TD(lambda) self-play run."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rl_agents.shared.self_play import BaseTrainConfig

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


@dataclass(frozen=True)
class TrainConfig(BaseTrainConfig):
    """TD(lambda) run settings."""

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
        super().__post_init__()
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if self.alpha < 0 or self.lambda_ < 0 or self.gamma < 0:
            raise ValueError("alpha, lambda_, and gamma must be non-negative")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
