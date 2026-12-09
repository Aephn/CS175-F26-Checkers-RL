#!/usr/bin/env python3
"""Cross-check reachable move sets against a Raven Checkers checkout."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checkers.board import BLACK, initial_board
from checkers.moves import apply_move, legal_moves
from checkers.raven import RavenAgent, RavenUnavailableError
from checkers.rules import winner


def crosscheck(raven_path: Path, games: int, max_turns: int, seed: int) -> int:
    rng = random.Random(seed)
    checked_positions = 0
    with RavenAgent(raven_path, depth=1, seed=seed) as raven:
        for game_index in range(games):
            board = initial_board()
            history = [board.copy()]
            player = BLACK
            for turn_index in range(max_turns):
                if winner(board, player, history) is not None:
                    break
                engine_moves = set(legal_moves(board, player))
                raven_moves = set(raven.external_legal_moves(board, player))
                checked_positions += 1
                if engine_moves != raven_moves:
                    raise AssertionError(
                        "move mismatch\n"
                        f"game={game_index} turn={turn_index} player={player}\n"
                        f"board={board!r}\n"
                        f"engine_only={sorted(engine_moves - raven_moves)!r}\n"
                        f"raven_only={sorted(raven_moves - engine_moves)!r}"
                    )
                move = rng.choice(sorted(engine_moves))
                board = apply_move(board, move, player)
                history.append(board.copy())
                player = -player
    return checked_positions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raven-path", type=Path)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        positions = crosscheck(args.raven_path, args.games, args.max_turns, args.seed)
    except RavenUnavailableError as error:
        raise SystemExit(str(error)) from error
    print(f"Raven cross-check passed: {positions} positions across {args.games} games")


if __name__ == "__main__":
    main()

