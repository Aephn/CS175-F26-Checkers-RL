"""Shared agent interface used by every Checkers RL architecture.

This module defines the ``Agent`` protocol: a callable that takes a board and
the side to move, then returns one legal move. That is the same contract
``checkers.game.play_game`` expects for ``black_fn`` and ``white_fn``.

Keep architecture-specific logic out of this file. TD, DQN, and human players
should all satisfy this interface so matches and training harnesses can swap
agents without changing the engine.
"""

from __future__ import annotations

from typing import Protocol

from checkers.moves import Move


class Agent(Protocol):
    """Any callable that selects a legal move for the side to play.

    Compatible with ``checkers.game.play_game`` as ``black_fn`` / ``white_fn``.
    Architectures (TD, DQN, ...) should implement this call signature.
    """

    def __call__(self, board: list[int], player: int) -> Move:
        ...


class LearningAgent(Agent, Protocol):
    """An ``Agent`` that learns online while ``play_game`` runs a self-play game.

    ``rl_agents.shared.self_play.run_self_play`` drives any implementation:
    ``reset_episode_state`` before each game, then ``finish_episode`` with the
    engine result once ``play_game`` returns.
    """

    def reset_episode_state(self) -> None:
        """Drop per-game state so the previous game cannot leak into the next."""
        ...

    def finish_episode(self, winner: int, /) -> None:
        """Close the game: ``1`` Black win, ``-1`` White win, ``0`` draw."""
        ...
