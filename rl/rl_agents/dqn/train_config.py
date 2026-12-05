"""Training-run hyperparameters for the DQN self-play loop.

Source of truth for a DQN train job: network size, optimizer and replay
settings, exploration schedule, and evaluation cadence. ``DQNConfig`` extends
the shared ``BaseTrainConfig`` (episode cap, milestones, gamma, seed, ply cap,
checkpoint directory) with those values for ``train.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rl_agents.shared.self_play import BaseTrainConfig

"""DEFAULT TRAINING HYPERPARAMETERS"""
EPISODE_CAP = 10_000
MILESTONES = (1000, 2000, 5000, 10000)
HIDDEN_SIZES = (256, 128)
LEARNING_RATE = 1e-3
GAMMA = 1.0  # rewards are bounded to [-1, 1] and games are finite
BATCH_SIZE = 64
BUFFER_CAPACITY = 100_000
LEARN_START = 1_000  # transitions required before the first gradient step
TRAIN_EVERY = 4  # plies between gradient steps
TARGET_SYNC_STEPS = 500  # gradient steps between target-network copies
MAX_GRAD_NORM = 10.0
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_PLIES = 200_000  # plies over which epsilon falls linearly
DRAW_REWARD = 0.0  # reward both seats receive for a draw
SEED = 0  # static for reproducibility
MAX_PLIES = 200
CHECKPOINT_DIR = Path("checkpoints/dqn")
EVAL_EVERY = 500  # episodes between win-rate checks vs a random player; 0 disables
EVAL_GAMES = 20
"""END TRAINING HYPERPARAMETERS"""


@dataclass(frozen=True)
class DQNConfig(BaseTrainConfig):
    """Hyperparameters for one DQN self-play run."""

    episode_cap: int = EPISODE_CAP
    milestones: tuple[int, ...] = MILESTONES
    gamma: float = GAMMA
    seed: int = SEED
    max_plies: int = MAX_PLIES
    checkpoint_dir: Path = field(default_factory=lambda: CHECKPOINT_DIR)
    hidden_sizes: tuple[int, ...] = HIDDEN_SIZES
    lr: float = LEARNING_RATE
    batch_size: int = BATCH_SIZE
    buffer_capacity: int = BUFFER_CAPACITY
    learn_start: int = LEARN_START
    train_every: int = TRAIN_EVERY
    target_sync_steps: int = TARGET_SYNC_STEPS
    max_grad_norm: float = MAX_GRAD_NORM
    eps_start: float = EPS_START
    eps_end: float = EPS_END
    eps_decay_plies: int = EPS_DECAY_PLIES
    draw_reward: float = DRAW_REWARD
    eval_every: int = EVAL_EVERY
    eval_games: int = EVAL_GAMES

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "batch_size",
            "buffer_capacity",
            "train_every",
            "target_sync_steps",
            "eps_decay_plies",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learn_start", "eval_every", "eval_games"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.learn_start < self.batch_size:
            raise ValueError("learn_start must be at least batch_size")
        if self.learn_start > self.buffer_capacity:
            raise ValueError("learn_start cannot exceed buffer_capacity")
        if not self.hidden_sizes or any(
            type(h) is not int or h < 1 for h in self.hidden_sizes
        ):
            raise ValueError("hidden_sizes must be a non-empty tuple of positive ints")
        if self.lr <= 0 or self.max_grad_norm <= 0:
            raise ValueError("lr and max_grad_norm must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.eps_end <= self.eps_start <= 1.0:
            raise ValueError("need 0 <= eps_end <= eps_start <= 1")
        if not -1.0 <= self.draw_reward <= 1.0:
            raise ValueError("draw_reward must be in [-1, 1]")
