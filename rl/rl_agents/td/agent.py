"""Unified TD(lambda) agent for live training and frozen matches."""

from __future__ import annotations

from pathlib import Path

from checkers.moves import Move
from checkers.search import alpha_beta

from rl_agent.td.checkpoints import load_checkpoint
from rl_agent.td.learner import TDLambdaUpdater
from rl_agent.td.linear_value import LinearValue


class TDAgent:
    """Callable ``(board, player) -> move`` for ``play_game``.

    Live mode shares one instance for both seats and updates online.
    Frozen mode loads a checkpoint and never updates weights or traces.
    """

    def __init__(
        self,
        value: LinearValue,
        *,
        depth: int,
        learning: bool = True,
        alpha: float = 0.01,
        lambda_: float = 0.7,
        gamma: float = 1.0,
    ) -> None:
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        self.value = value
        self.depth = depth
        self.learning = bool(learning)
        self._updater: TDLambdaUpdater | None
        if self.learning:
            self._updater = TDLambdaUpdater(
                value, alpha=alpha, lambda_=lambda_, gamma=gamma
            )
        else:
            self._updater = None
        self._prev_phi = None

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
    ) -> TDAgent:
        value, meta = load_checkpoint(directory)
        resolved_depth = depth if depth is not None else int(meta["depth"])
        resolved_alpha = 0.01 if alpha is None else alpha
        resolved_lambda = 0.7 if lambda_ is None else lambda_
        resolved_gamma = 1.0 if gamma is None else gamma
        if learning:
            if alpha is None and "alpha" in meta:
                resolved_alpha = float(meta["alpha"])
            if lambda_ is None and "lambda" in meta:
                resolved_lambda = float(meta["lambda"])
            if gamma is None and "gamma" in meta:
                resolved_gamma = float(meta["gamma"])
        return cls(
            value,
            depth=resolved_depth,
            learning=learning,
            alpha=resolved_alpha,
            lambda_=resolved_lambda,
            gamma=resolved_gamma,
        )

    def __call__(self, board: list[int], player: int) -> Move:
        if self.learning:
            if self._updater is None:
                raise RuntimeError("learning agent is missing TD updater")
            if self._prev_phi is not None:
                v_s = self.value.value_from_phi(self._prev_phi)
                v_sp = self.value(board)
                self._updater.step(
                    phi_s=self._prev_phi, v_s=v_s, v_sp=v_sp, reward=0.0
                )
            self._prev_phi = self.value.features(board)

        return alpha_beta(board, player, self.depth, evaluate=self.value.evaluate)

    def finish_episode(self, reward: float) -> None:
        """Apply the terminal TD update after ``play_game`` returns."""
        if not self.learning:
            return
        if self._updater is None:
            raise RuntimeError("learning agent is missing TD updater")
        if self._prev_phi is None:
            self._updater.reset_traces()
            return
        v_s = self.value.value_from_phi(self._prev_phi)
        self._updater.terminal_step(phi_s=self._prev_phi, v_s=v_s, reward=float(reward))
        self._prev_phi = None
        self._updater.reset_traces()

    def reset_episode_state(self) -> None:
        """Clear traces and prior state without a weight update."""
        self._prev_phi = None
        if self._updater is not None:
            self._updater.reset_traces()
