"""Agent-facing game loop and result recording."""

from __future__ import annotations

from collections.abc import Callable

from checkers.board import BLACK, WHITE, initial_board
from checkers.moves import Move, apply_move
from checkers.rules import winner

Agent = Callable[[list[int], int], Move]


def _result(
    result: int, moves: list[Move], boards: list[list[int]]
) -> dict[str, object]:
    return {
        "winner": result,
        "plies": len(moves),
        "moves": moves.copy(),
        "boards": [board.copy() for board in boards],
    }


def play_game(
    black_fn: Agent,
    white_fn: Agent,
    opening: list[tuple[int, int]] | None = None,
    max_plies: int = 200,
) -> dict[str, object]:
    """Play one game between two agents and return its complete record."""
    if not callable(black_fn) or not callable(white_fn):
        raise ValueError("black_fn and white_fn must be callable")
    if type(max_plies) is not int or max_plies < 0:
        raise ValueError("max_plies must be a non-negative integer")
    if opening is not None and (
        not isinstance(opening, list) or len(opening) != 3
    ):
        raise ValueError("opening must be None or a list of exactly three moves")
    if opening is not None and max_plies < len(opening):
        raise ValueError("max_plies cannot end before the opening is complete")

    board = initial_board()
    boards = [board.copy()]
    moves: list[Move] = []
    player = BLACK

    if opening is not None:
        for player, move in zip((BLACK, WHITE, BLACK), opening):
            board = apply_move(board, move, player)
            moves.append(move)
            boards.append(board.copy())
        player = WHITE

    while True:
        game_winner = winner(board, player, boards)
        if game_winner is not None:
            return _result(game_winner, moves, boards)
        if len(moves) >= max_plies:
            return _result(0, moves, boards)

        agent = black_fn if player == BLACK else white_fn
        move = agent(board.copy(), player)
        board = apply_move(board, move, player)
        moves.append(move)
        boards.append(board.copy())
        player = -player

