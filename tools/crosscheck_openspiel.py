#!/usr/bin/env python3
"""Cross-check reachable move sets against OpenSpiel.

OpenSpiel is an optional development dependency. It represents each jump in a
multi-jump as a separate action, so this adapter combines them into the engine's
full-turn move paths before comparing.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import pyspiel
except ImportError as error:  # pragma: no cover - optional dependency
    raise SystemExit(
        "OpenSpiel is not installed. Install the optional 'open_spiel' package "
        "in a development environment."
    ) from error

from checkers.board import BLACK, initial_board, rc_to_square, square_to_rc
from checkers.moves import Move, apply_move, legal_moves


@dataclass(frozen=True)
class OpenSpielTurn:
    move: Move
    actions: tuple[int, ...]


def _open_coord_to_square(coord: str) -> int:
    """Map OpenSpiel algebraic coordinates to this engine's rotated board."""
    open_col = ord(coord[0]) - ord("a")
    open_row = 8 - int(coord[1])
    square = rc_to_square(7 - open_row, 7 - open_col)
    if square is None:
        raise AssertionError(f"OpenSpiel action uses a light square: {coord}")
    return square


def _action_segment(state, action: int) -> tuple[int, int]:
    notation = state.action_to_string(action)
    if len(notation) != 4:
        raise AssertionError(f"unexpected OpenSpiel action: {notation}")
    return _open_coord_to_square(notation[:2]), _open_coord_to_square(notation[2:])


def _open_spiel_turns(state) -> list[OpenSpielTurn]:
    """Expand OpenSpiel actions into complete engine-style turns."""
    actor = state.current_player()
    turns: list[OpenSpielTurn] = []

    def extend(node, path: Move, actions: tuple[int, ...]) -> None:
        for action in node.legal_actions():
            start, landing = _action_segment(node, action)
            if path and start != path[-1]:
                raise AssertionError("OpenSpiel continued a jump with another piece")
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


def _open_spiel_board(state) -> list[int]:
    lines = str(state).splitlines()[:8]
    open_board = [line[1:] for line in lines]
    symbols = {"o": 1, "8": 2, "+": -1, "*": -2, ".": 0}
    board = [0] * 32
    for square in range(32):
        row, col = square_to_rc(square)
        board[square] = symbols[open_board[7 - row][7 - col]]
    return board


def crosscheck(games: int, max_turns: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    checked_positions = 0
    completed_games = 0

    for game_index in range(games):
        state = pyspiel.load_game("checkers").new_initial_state()
        board = initial_board()
        player = BLACK

        for turn_index in range(max_turns):
            if state.is_terminal():
                completed_games += 1
                break

            open_turns = _open_spiel_turns(state)
            open_by_move = {turn.move: turn for turn in open_turns}
            engine_moves = set(legal_moves(board, player))
            open_moves = set(open_by_move)
            checked_positions += 1

            if engine_moves != open_moves:
                raise AssertionError(
                    "move mismatch\n"
                    f"game={game_index} turn={turn_index} player={player}\n"
                    f"board={board!r}\n"
                    f"engine_only={sorted(engine_moves - open_moves)!r}\n"
                    f"openspiel_only={sorted(open_moves - engine_moves)!r}"
                )

            move = rng.choice(sorted(engine_moves))
            board = apply_move(board, move, player)
            for action in open_by_move[move].actions:
                state.apply_action(action)

            if board != _open_spiel_board(state):
                raise AssertionError(
                    "board mismatch\n"
                    f"game={game_index} turn={turn_index} move={move!r}\n"
                    f"engine={board!r}\n"
                    f"openspiel={_open_spiel_board(state)!r}"
                )
            player = -player
        else:
            completed_games += 1

    return checked_positions, completed_games


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    positions, games = crosscheck(args.games, args.max_turns, args.seed)
    print(f"OpenSpiel cross-check passed: {positions} positions across {games} games")


if __name__ == "__main__":
    main()

