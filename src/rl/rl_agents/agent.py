"""Call signature ``play_game`` expects, plus hooks for agents that learn."""

from __future__ import annotations

from typing import Protocol

from checkers.moves import Move


class Agent(Protocol):
    """``(board, player) -> move``, same as ``play_game``'s black and white callables."""

    def __call__(self, board: list[int], player: int) -> Move:
        ...


class LearningAgent(Agent, Protocol):
    """Agent that resets between games and applies the result when a game ends."""

    def reset_episode_state(self) -> None:
        """Drop per-game state so the previous game cannot leak into the next."""
        ...

    def finish_episode(self, winner: int, /) -> None:
        """Close the game: ``1`` Black win, ``-1`` White win, ``0`` draw."""
        ...
