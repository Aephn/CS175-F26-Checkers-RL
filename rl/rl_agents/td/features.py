"""Black-relative board features for the linear value function."""

from __future__ import annotations

import numpy as np

from checkers.board import (
    BLACK_KING,
    BLACK_MAN,
    WHITE_KING,
    WHITE_MAN,
    rc_to_square,
    square_to_rc,
)

FEATURE_SCHEMA_ID = "td_linear_v1"
FEATURE_DIM = 11

# Dark squares with row in {2,3,4,5} and col in {2,3,4,5}.
CENTER_SQUARES: tuple[int, ...] = tuple(
    sq
    for row in range(2, 6)
    for col in range(2, 6)
    if (sq := rc_to_square(row, col)) is not None
)


def feature_vector(board: list[int]) -> np.ndarray:
    """Return the normalized feature vector φ(board).

    Man features exclude kings. Back-rank features count men and kings.
    White man advancement uses (7 - row) so larger values mean more advance
    toward row 0.
    """
    if not isinstance(board, list) or len(board) != 32:
        raise ValueError("board must be a list of 32 integers")

    black_men = 0
    black_kings = 0
    white_men = 0
    white_kings = 0
    black_man_row_sum = 0
    white_man_advancement = 0
    black_back = 0
    white_back = 0
    center_control = 0
    total_pieces = 0

    for sq, piece in enumerate(board):
        if piece == 0:
            continue
        total_pieces += 1
        row, _col = square_to_rc(sq)

        if piece == BLACK_MAN:
            black_men += 1
            black_man_row_sum += row
        elif piece == BLACK_KING:
            black_kings += 1
        elif piece == WHITE_MAN:
            white_men += 1
            white_man_advancement += 7 - row
        elif piece == WHITE_KING:
            white_kings += 1
        else:
            raise ValueError("board contains an invalid piece value")

        if piece in (BLACK_MAN, BLACK_KING) and row <= 1:
            black_back += 1
        if piece in (WHITE_MAN, WHITE_KING) and row >= 6:
            white_back += 1

    for sq in CENTER_SQUARES:
        piece = board[sq]
        if piece in (BLACK_MAN, BLACK_KING):
            center_control += 1
        elif piece in (WHITE_MAN, WHITE_KING):
            center_control -= 1

    center_size = len(CENTER_SQUARES)
    phi = np.array(
        [
            black_men / 12.0,
            black_kings / 12.0,
            white_men / 12.0,
            white_kings / 12.0,
            black_man_row_sum / (12.0 * 7.0),
            white_man_advancement / (12.0 * 7.0),
            black_back / 8.0,
            white_back / 8.0,
            center_control / float(center_size),
            total_pieces / 24.0,
            1.0,
        ],
        dtype=np.float64,
    )
    if phi.shape != (FEATURE_DIM,):
        raise RuntimeError("feature dimension mismatch")
    return phi
