"""Playable TD(lambda) agent for training and evaluation matches.

``TDAgent`` implements the shared ``(board, player) -> move`` interface used by
``play_game``. In live mode it runs online TD updates between plies, then
selects a move with engine alpha-beta whose leaf evaluator is the current
linear value function. In frozen mode (typical for checkpoints) it only
searches and never changes weights or eligibility traces.

Use one shared live instance as both Black and White during self-play. Load
separate frozen instances from checkpoints to pit milestones or play a human.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from checkers.moves import Move, legal_moves
from checkers.search import alpha_beta

from rl_agents.td.learner import TDLambdaUpdater
from rl_agents.td.model import LinearValueFunction, load_checkpoint
from rl_agents.td.train_config import ALPHA, LAMBDA_, GAMMA


class TDAgent:
    """Callable ``(board, player) -> move`` for ``play_game``.

    Live mode shares one instance for both seats and updates online.
    Frozen mode loads a checkpoint and never updates weights or traces.
    """

    def __init__(
        self,
        value_func: LinearValueFunction,
        *,
        depth: int,
        learning: bool = True,
        alpha: float = ALPHA,
        lambda_: float = LAMBDA_,
        gamma: float = GAMMA,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Build an agent that searches with ``value_func`` and optionally learns.

        value_func: linear value function. Search reads it; learning updates its weights.
        depth: alpha-beta depth in plies. Must be a positive integer.
        learning: run online TD updates when True. False searches and does not learn.
        alpha: TD step size. Defaults to ``ALPHA`` in the training config.
        lambda_: eligibility-trace decay. Defaults to ``LAMBDA_``.
        gamma: discount on the next state's value. Defaults to ``GAMMA``.
        epsilon: probability in [0, 1] of playing a uniformly random legal move
            instead of the search move. ``0`` (default) is fully greedy, which is
            what evaluation and frozen play should use.
        rng: generator for exploration draws. ``None`` creates an unseeded one.
        """
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")

        self.value_func = value_func
        self.depth = depth
        self.epsilon = float(epsilon)
        self._rng = rng if rng is not None else np.random.default_rng()
        self.learning = bool(learning)
        self._updater: TDLambdaUpdater | None = None
        self._prev_phi = None

        if self.learning:
            self._updater = TDLambdaUpdater(
                value_func, alpha=alpha, lambda_=lambda_, gamma=gamma
            )

    @classmethod
    def from_checkpoint(
        cls,
        directory: Path | str,
        *,
        learning: bool = False,
        depth: int | None = None,
        alpha: float | None = None,
        lambda_: float | None = None,
        gamma: float | None = None,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> TDAgent:
        """Load weights from a checkpoint and return an agent.

        directory: folder containing ``weights.npy`` and ``meta.json`` of the model.
        learning: resume online TD updates when True. Defaults to frozen play.
        depth: alpha-beta depth in plies. ``None`` keeps the depth saved in the checkpoint.
        alpha: TD step size.
        lambda_: eligibility-trace decay.
        gamma: discount on the next state's value.
        epsilon: random-move probability. Defaults to 0 (greedy).
        rng: generator for exploration draws.
        """
        value_func, meta = load_checkpoint(directory)

        resolved_depth = depth if depth is not None else int(meta["depth"])
        resolved_alpha = ALPHA if alpha is None else alpha
        resolved_lambda = LAMBDA_ if lambda_ is None else lambda_
        resolved_gamma = GAMMA if gamma is None else gamma

        if learning:
            if alpha is None and "alpha" in meta:
                resolved_alpha = float(meta["alpha"])
            if lambda_ is None and "lambda" in meta:
                resolved_lambda = float(meta["lambda"])
            if gamma is None and "gamma" in meta:
                resolved_gamma = float(meta["gamma"])

        return cls(
            value_func,
            depth=resolved_depth,
            learning=learning,
            alpha=resolved_alpha,
            lambda_=resolved_lambda,
            gamma=resolved_gamma,
            epsilon=epsilon,
            rng=rng,
        )

    def __call__(self, board: list[int], player: int) -> Move:
        """Return a move, learning from the previous ply first when live.

        board: position to move from, as the engine's 32-int piece list.
        player: side to move. ``1`` is Black, ``-1`` is White.
        """
        if self.learning:
            if self._updater is None:
                raise RuntimeError(
                    "learning agent is missing TD updater, there was some misconfiguration..."
                )
            if self._prev_phi is not None:
                v_s = self.value_func.value_from_phi(self._prev_phi)
                v_sp = self.value_func(board)
                self._updater.step(phi_s=self._prev_phi, v_s=v_s, v_sp=v_sp, reward=0.0)
            self._prev_phi = self.value_func.features(board)

        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            moves = legal_moves(board, player)
            if moves:
                return moves[int(self._rng.integers(len(moves)))]

        return alpha_beta(board, player, self.depth, evaluate=self.value_func.evaluate)

    def finish_episode(self, reward: float) -> None:
        """Apply the terminal TD update, then clear this episode's state.

        reward: game result on the same Black-positive scale as the value
        function. ``1`` is a Black win, ``-1`` a White win, ``0`` a draw.
        Frozen agents ignore it.
        """
        if not self.learning:
            return
        if self._updater is None:
            raise RuntimeError("learning agent is missing TD updater")
        if self._prev_phi is None:
            self._updater.reset_traces()
            return
        v_s = self.value_func.value_from_phi(self._prev_phi)
        self._updater.terminal_step(phi_s=self._prev_phi, v_s=v_s, reward=float(reward))
        self._prev_phi = None
        self._updater.reset_traces()

    def reset_episode_state(self) -> None:
        """Forget the previous board and eligibility traces.

        Weights stay as they are. Call before the next game so the last
        episode cannot leak into it.
        """
        self._prev_phi = None
        if self._updater is not None:
            self._updater.reset_traces()
