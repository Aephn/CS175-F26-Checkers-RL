#!/usr/bin/env python3
"""Private newline-delimited JSON bridge to a Raven Checkers checkout."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _write(payload: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raven-path", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.raven_path.resolve()))
    try:
        from ai.games import alphabeta_search
        from game.checkers import Checkerboard, Checkers
        from util.globalconst import BLACK, FREE, KING, MAN, VERSION, WHITE
    except Exception as error:
        _write({"error": f"could not import Raven core: {error}"})
        return

    random.seed(args.seed)
    raven_squares = tuple(Checkerboard.valid_squares)
    engine_square = {
        square: index ^ 3 for index, square in enumerate(raven_squares)
    }
    piece_to_raven = {
        0: FREE,
        1: BLACK | MAN,
        2: BLACK | KING,
        -1: WHITE | MAN,
        -2: WHITE | KING,
    }

    def load_position(board: object, player: object):
        if (
            not isinstance(board, list)
            or len(board) != 32
            or any(type(piece) is not int or piece not in piece_to_raven for piece in board)
        ):
            raise ValueError("board must contain 32 valid engine pieces")
        if type(player) is not int or player not in (-1, 1):
            raise ValueError("player must be +1 or -1")
        game = Checkers()
        state = game.curr_state
        state.clear()
        for square, piece in enumerate(board):
            raven_square = raven_squares[square ^ 3]
            state.squares[raven_square] = piece_to_raven[piece]
        state.to_move = BLACK if player == 1 else WHITE
        state.update_piece_count()
        state.reset_undo()
        return game, state

    def move_path(move) -> list[int]:
        affected = move.affected_squares
        if len(affected) < 2:
            raise ValueError("Raven returned an incomplete move")
        positions = affected if len(affected) == 2 else affected[::2]
        return [engine_square[item[0]] for item in positions]

    _write({"ready": True, "protocol": 1, "version": VERSION})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            game, state = load_position(request.get("board"), request.get("player"))
            operation = request.get("op")
            if operation == "legal_moves":
                moves = [move_path(move) for move in game.legal_moves(state)]
            elif operation == "choose":
                if not game.legal_moves(state):
                    raise ValueError("Raven cannot move from a terminal position")
                moves = [move_path(alphabeta_search(state, game, d=args.depth))]
            else:
                raise ValueError(f"unknown operation: {operation}")
            _write({"moves": moves})
        except Exception as error:
            _write({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()

