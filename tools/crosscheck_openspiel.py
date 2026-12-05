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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import pyspiel
except ImportError as error:  # pragma: no cover - optional dependency
    raise SystemExit(
        "OpenSpiel is optional. Install it with: python3 -m pip install open_spiel"
    ) from error

from checkers.board import BLACK, initial_board
from checkers.moves import apply_move, legal_moves
from checkers.openspiel import open_spiel_board, open_spiel_turns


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

            open_turns = open_spiel_turns(state)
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

            if board != open_spiel_board(state):
                raise AssertionError(
                    "board mismatch\n"
                    f"game={game_index} turn={turn_index} move={move!r}\n"
                    f"engine={board!r}\n"
                    f"openspiel={open_spiel_board(state)!r}"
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

