"""Board representation and coordinate helpers."""

from __future__ import annotations

import numpy as np

EMPTY = 0
BLACK_MAN = 1
BLACK_KING = 2
WHITE_MAN = -1
WHITE_KING = -2

BLACK = 1
WHITE = -1

BOARD_ROWS = 8
PLAYABLE_SQUARES = 32
VALID_PIECES = frozenset({EMPTY, BLACK_MAN, BLACK_KING, WHITE_MAN, WHITE_KING})

_PIECE_SYMBOLS = {
    EMPTY: ".",
    BLACK_MAN: "b",
    BLACK_KING: "B",
    WHITE_MAN: "w",
    WHITE_KING: "W",
}


def _validate_board(board: list[int]) -> None:
    if not isinstance(board, list) or len(board) != PLAYABLE_SQUARES:
        raise ValueError("board must be a list of 32 integers")
    if any(type(piece) is not int or piece not in VALID_PIECES for piece in board):
        raise ValueError("board contains an invalid piece value")


def _validate_player(player: int) -> None:
    if type(player) is not int or player not in (BLACK, WHITE):
        raise ValueError("player must be +1 (Black) or -1 (White)")


def square_to_rc(sq: int) -> tuple[int, int]:
    """Convert a 0-31 playable-square index to an 8x8 coordinate."""
    if type(sq) is not int or not 0 <= sq < PLAYABLE_SQUARES:
        raise ValueError("square must be an integer from 0 through 31")
    row, offset = divmod(sq, 4)
    col = 2 * offset + (1 if row % 2 == 0 else 0)
    return row, col


def rc_to_square(row: int, col: int) -> int | None:
    """Convert an 8x8 coordinate to its playable-square index.

    Light squares return ``None``. Out-of-bounds coordinates are invalid.
    """
    if type(row) is not int or type(col) is not int:
        raise ValueError("row and col must be integers")
    if not (0 <= row < BOARD_ROWS and 0 <= col < BOARD_ROWS):
        raise ValueError("row and col must be between 0 and 7")
    if (row + col) % 2 == 0:
        return None
    return row * 4 + col // 2


def initial_board() -> list[int]:
    """Return the standard initial American checkers position."""
    return [BLACK_MAN] * 12 + [EMPTY] * 8 + [WHITE_MAN] * 12


def encode(board: list[int]) -> np.ndarray:
    """Return a stable, independent 32-element encoding for learning code."""
    _validate_board(board)
    return np.array(board, dtype=np.int8, copy=True)


def format_board(board: list[int]) -> str:
    """Return a human-readable 8x8 rendering without modifying the board."""
    _validate_board(board)
    lines = ["    0 1 2 3 4 5 6 7"]
    for row in range(BOARD_ROWS):
        cells: list[str] = []
        for col in range(BOARD_ROWS):
            square = rc_to_square(row, col)
            cells.append(" " if square is None else _PIECE_SYMBOLS[board[square]])
        lines.append(f"{row} | " + " ".join(cells))
    lines.append("    b/B = Black, w/W = White, . = empty")
    return "\n".join(lines)

