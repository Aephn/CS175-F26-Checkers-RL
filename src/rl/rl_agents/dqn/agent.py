"""DQN agent. Scores each legal afterstate and plays the best one.

While learning, each call finishes the previous ply's transition.
``finish_episode`` closes the last move with the game result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from checkers.moves import Move, apply_move, legal_moves
from rl_agents.dqn.learner import DQNLearner
from rl_agents.dqn.model import (
    QNetwork,
    canonical_boards,
    encode_canonical,
    load_checkpoint,
)

_EMPTY_NEXT = np.zeros((0, 32), dtype=np.int8)


class DQNAgent:
    """Callable ``(board, player) -> move`` for ``play_game``."""

    def __init__(
        self,
        net: QNetwork,
        *,
        learner: DQNLearner | None = None,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Play with ``net``. Pass a ``learner`` to train; omit it to freeze."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.net = net
        self.learner = learner
        self.epsilon = epsilon
        self.rng = rng if rng is not None else np.random.default_rng()
        self._pending: np.ndarray | None = None  # canonical afterstate of last ply
        self._pending_player: int = 0

    @property
    def learning(self) -> bool:
        """True when a learner is attached."""
        return self.learner is not None

    @classmethod
    def from_checkpoint(
        cls,
        directory: Path | str,
        *,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> DQNAgent:
        """Load a frozen agent from a checkpoint folder.

        directory: folder containing ``model.pt`` and ``meta.json``.
        epsilon: optional exploration rate (0 is fully greedy).
        rng: generator for exploration.
        """
        net, _meta = load_checkpoint(directory)
        return cls(net, epsilon=epsilon, rng=rng)

    def __call__(self, board: list[int], player: int) -> Move:
        """Return a move. A live agent stores the previous ply's transition first."""
        moves = legal_moves(board, player)
        if not moves:
            raise ValueError("cannot choose a move in a position with no legal moves")
        afterstates = [apply_move(board, move, player) for move in moves]
        canon = canonical_boards(afterstates, player)  # (k, 32), mover's view

        if self.learner is not None and self._pending is not None:
            # These replies are the opponent's options after the previous ply.
            self.learner.buffer.push(self._pending, 0.0, False, canon)

        eps = self.learner.epsilon() if self.learner is not None else self.epsilon
        if eps > 0.0 and self.rng.random() < eps:
            choice = int(self.rng.integers(len(moves)))
        else:
            choice = self._best_index(canon)

        if self.learner is not None:
            self._pending = canon[choice].copy()
            self._pending_player = player
            self.learner.on_ply()
        return moves[choice]

    def _best_index(self, canon: np.ndarray) -> int:
        """Index of the highest-valued afterstate (first one on ties)."""
        with torch.no_grad():
            values = self.net(torch.from_numpy(encode_canonical(canon)))
        return int(torch.argmax(values).item())

    def finish_episode(self, winner: int) -> None:
        """Close the final transition with the game result, then clear state.

        winner: engine result, ``1`` Black win, ``-1`` White win, ``0`` draw.
        Frozen agents ignore it.
        """
        if self.learner is None:
            return
        if self._pending is not None:
            if winner == 0:
                reward = self.learner.config.draw_reward
            else:
                reward = 1.0 if winner == self._pending_player else -1.0
            self.learner.buffer.push(self._pending, reward, True, _EMPTY_NEXT)
        self.reset_episode_state()

    def reset_episode_state(self) -> None:
        """Forget the pending ply. Call before each new game so none leaks over."""
        self._pending = None
        self._pending_player = 0
