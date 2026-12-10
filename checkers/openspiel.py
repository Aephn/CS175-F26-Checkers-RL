"""Optional OpenSpiel opponents for independent engine evaluation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from checkers.board import BLACK, WHITE, _validate_board, rc_to_square, square_to_rc
from checkers.evaluation import AdjudicatedDraw
from checkers.moves import Move, apply_move, legal_moves


class OpenSpielUnavailableError(RuntimeError):
    """Raised when the optional OpenSpiel dependency is unavailable."""


@dataclass(frozen=True)
class OpenSpielTurn:
    """One complete engine turn and its one-or-more OpenSpiel actions."""

    move: Move
    actions: tuple[int, ...]


def open_coord_to_square(coord: str) -> int:
    """Map an OpenSpiel coordinate to this engine's rotated 0-31 square."""
    if not isinstance(coord, str) or len(coord) != 2:
        raise ValueError("OpenSpiel coordinate must have file and rank")
    open_col = ord(coord[0]) - ord("a")
    try:
        open_row = 8 - int(coord[1])
    except ValueError as error:
        raise ValueError(f"invalid OpenSpiel coordinate: {coord}") from error
    if not (0 <= open_col < 8 and 0 <= open_row < 8):
        raise ValueError(f"invalid OpenSpiel coordinate: {coord}")
    square = rc_to_square(7 - open_row, 7 - open_col)
    if square is None:
        raise ValueError(f"OpenSpiel coordinate is a light square: {coord}")
    return square


def action_segment(state: Any, action: int) -> tuple[int, int]:
    """Convert one OpenSpiel action into an engine start/landing segment."""
    notation = state.action_to_string(action)
    if not isinstance(notation, str) or len(notation) != 4:
        raise ValueError(f"unexpected OpenSpiel action: {notation}")
    return open_coord_to_square(notation[:2]), open_coord_to_square(notation[2:])


def open_spiel_turns(state: Any) -> list[OpenSpielTurn]:
    """Expand OpenSpiel actions into complete engine-style turns."""
    if state.is_terminal():
        return []
    actor = state.current_player()
    turns: list[OpenSpielTurn] = []

    def extend(node: Any, path: Move, actions: tuple[int, ...]) -> None:
        for action in node.legal_actions():
            start, landing = action_segment(node, action)
            if path and start != path[-1]:
                raise ValueError("OpenSpiel continued a jump with another piece")
            child = node.clone()
            child.apply_action(action)
            next_path = path + (landing,) if path else (start, landing)
            next_actions = actions + (action,)
            if not child.is_terminal() and child.current_player() == actor:
                extend(child, next_path, next_actions)
            else:
                turns.append(OpenSpielTurn(next_path, next_actions))

    extend(state, (), ())
    return turns


def open_spiel_board(state: Any) -> list[int]:
    """Convert the text board from an OpenSpiel checkers state."""
    lines = str(state).splitlines()[:8]
    if len(lines) != 8 or any(len(line) < 9 for line in lines):
        raise ValueError("unexpected OpenSpiel checkers board")
    open_board = [line[1:9] for line in lines]
    symbols = {"o": 1, "8": 2, "+": -1, "*": -2, ".": 0}
    board = [0] * 32
    try:
        for square in range(32):
            row, col = square_to_rc(square)
            board[square] = symbols[open_board[7 - row][7 - col]]
    except KeyError as error:
        raise ValueError(f"unexpected OpenSpiel piece symbol: {error.args[0]}") from error
    return board


def _engine_player(state: Any) -> int:
    player = state.current_player()
    if player == 0:
        return BLACK
    if player == 1:
        return WHITE
    raise ValueError(f"unexpected OpenSpiel player: {player}")


def _apply_actions(state: Any, actions: tuple[int, ...]) -> Any:
    child = state.clone()
    for action in actions:
        child.apply_action(action)
    return child


def _load_openspiel() -> tuple[Any, Any]:
    try:
        import pyspiel
        from open_spiel.python.algorithms import mcts
    except ImportError as error:
        raise OpenSpielUnavailableError(
            "OpenSpiel is optional. Install it with: python3 -m pip install open_spiel"
        ) from error
    return pyspiel, mcts


class OpenSpielAgent:
    """Callable random or MCTS opponent backed by OpenSpiel checkers.

    The adapter keeps an OpenSpiel state synchronized with boards received from
    ``play_game``. Up to four unseen turns are accepted on first use so either
    color works after an official three-move opening without changing the API.
    """

    def __init__(
        self,
        kind: str = "mcts",
        *,
        seed: int = 0,
        simulations: int = 500,
        rollouts: int = 1,
        uct_c: float = 1.4142135623730951,
    ) -> None:
        if kind not in ("random", "mcts"):
            raise ValueError("kind must be 'random' or 'mcts'")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer from 0 through 2^32 - 1")
        if type(simulations) is not int or simulations < 1:
            raise ValueError("simulations must be a positive integer")
        if type(rollouts) is not int or rollouts < 1:
            raise ValueError("rollouts must be a positive integer")
        if (
            type(uct_c) not in (int, float)
            or not math.isfinite(uct_c)
            or uct_c <= 0
        ):
            raise ValueError("uct_c must be positive")

        pyspiel, mcts = _load_openspiel()
        self.kind = kind
        self._rng = random.Random(seed)
        self._game = pyspiel.load_game("checkers")
        self._state = self._game.new_initial_state()
        self._has_moved = False
        self._bot = None
        if kind == "mcts":
            numpy_rng = np.random.RandomState(seed)
            evaluator = mcts.RandomRolloutEvaluator(rollouts, numpy_rng)
            self._bot = mcts.MCTSBot(
                self._game,
                float(uct_c),
                simulations,
                evaluator,
                random_state=numpy_rng,
            )

    def reset(self) -> None:
        """Reset synchronization to the standard initial state."""
        self._state = self._game.new_initial_state()
        self._has_moved = False

    @staticmethod
    def _matches(state: Any, board: list[int], player: int) -> bool:
        return (
            not state.is_terminal()
            and _engine_player(state) == player
            and open_spiel_board(state) == board
        )

    def _sync(self, board: list[int], player: int) -> None:
        if self._state.is_terminal():
            raise AdjudicatedDraw(
                "OpenSpiel reached its 40-ply captureless draw boundary"
            )
        frontier = [self._state]
        max_depth = 1 if self._has_moved else 4
        for depth in range(max_depth + 1):
            matches = [state for state in frontier if self._matches(state, board, player)]
            if matches:
                self._state = matches[0]
                return
            if any(
                state.is_terminal()
                and state.returns()[0] == 0
                and open_spiel_board(state) == board
                for state in frontier
            ):
                raise AdjudicatedDraw(
                    "OpenSpiel reached its 40-ply captureless draw boundary"
                )
            if depth == max_depth:
                break
            frontier = [
                _apply_actions(state, turn.actions)
                for state in frontier
                if not state.is_terminal()
                for turn in open_spiel_turns(state)
            ]
        raise ValueError(
            f"could not synchronize OpenSpiel state within {max_depth} unseen turns"
        )

    def _mcts_turn(self) -> OpenSpielTurn:
        actor = self._state.current_player()
        path: Move = ()
        actions: tuple[int, ...] = ()
        while True:
            action = self._bot.step(self._state)
            start, landing = action_segment(self._state, action)
            if path and start != path[-1]:
                raise ValueError("OpenSpiel MCTS continued a jump with another piece")
            path = path + (landing,) if path else (start, landing)
            actions += (action,)
            self._state.apply_action(action)
            if self._state.is_terminal() or self._state.current_player() != actor:
                return OpenSpielTurn(path, actions)

    def __call__(self, board: list[int], player: int) -> Move:
        _validate_board(board)
        if type(player) is not int or player not in (BLACK, WHITE):
            raise ValueError("player must be +1 (Black) or -1 (White)")
        self._sync(board, player)

        if self.kind == "random":
            turn = self._rng.choice(open_spiel_turns(self._state))
            self._state = _apply_actions(self._state, turn.actions)
        else:
            turn = self._mcts_turn()

        if turn.move not in legal_moves(board, player):
            raise ValueError(f"OpenSpiel returned an illegal engine move: {turn.move}")
        expected = apply_move(board, turn.move, player)
        actual = open_spiel_board(self._state)
        if expected != actual:
            raise ValueError("OpenSpiel and engine boards diverged after the selected move")
        self._has_moved = True
        return turn.move

