"""Shared agent interface for ``play_game``."""

from __future__ import annotations

from typing import Protocol

from checkers.moves import Move


class Agent(Protocol):
    """Any callable that selects a legal move for the side to play.

    Compatible with ``checkers.game.play_game`` as ``black_fn`` / ``white_fn``.
    Architectures (TD, DQN, …) should implement this call signature.
    """

    def __call__(self, board: list[int], player: int) -> Move:
        ...
