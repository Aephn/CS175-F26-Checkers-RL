"""Board feature extraction for the TD(lambda) linear value function.

Converts a 32-square Checkers board into a fixed-length 1xn numeric vector
``phi(board)``. Features are Black-relative (or paired Black/White counts) and
normalized so piece counts, advancement, back-rank occupancy, center control,
and a bias term sit on comparable scales.

This vector is the only board encoding the linear model sees. Alpha-beta leaf
evaluation and TD updates both call into this module. Side-to-move is not a
feature: search receives ``player`` separately. Edit the feature list carefully
and bump ``FEATURE_SCHEMA_ID`` when the layout changes so old checkpoints fail
loudly instead of loading into the wrong shape.
"""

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

# NOTE: MAKE SURE TO UPDATE THIS WHEN THE FEATURES CHANGE!!!
"""FEATURE PARAMS"""
FEATURE_SCHEMA_ID = "td_linear_v1"
FEATURE_DIM = 11
"""END FEATURE PARAMS"""

"""BOARD CONSTANTS"""
PIECE_CNT = 12.0  # per side white/black
RANK_CNT = 8.0
TOTAL_PIECES = 24.0
ADVANCEMENT = 12.0 * 7.0

# Dark squares with row in {2,3,4,5} and col in {2,3,4,5}.
CENTER_SQUARES: tuple[int, ...] = tuple(
    sq
    for row in range(2, 6)
    for col in range(2, 6)
    if (sq := rc_to_square(row, col)) is not None
)
"""END BOARD CONSTANTS"""


def feature_vector(board: list[int]) -> np.ndarray:
    """Return the normalized feature vector phi(board).

    board: position as the engine's 32-int piece list.

    Function computes entire set of features in a single pass.

    Man features exclude kings. Back-rank features count men and kings.
    White man advancement uses (7 - row) so larger values mean more advance
    toward row 0.

    NOTE: Currently using "td_linearv1" features!!!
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

        # piece counting + advancement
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

        # back-rank counting
        if piece in (BLACK_MAN, BLACK_KING) and row <= 1:
            black_back += 1
        if piece in (WHITE_MAN, WHITE_KING) and row >= 6:
            white_back += 1

    # center piece control counting
    for sq in CENTER_SQUARES:
        piece = board[sq]
        if piece in (BLACK_MAN, BLACK_KING):
            center_control += 1
        elif piece in (WHITE_MAN, WHITE_KING):
            center_control -= 1

    # build final feature vector (phi) normalized
    center_size = len(CENTER_SQUARES)
    phi = np.array(
        [
            black_men / PIECE_CNT,
            black_kings / PIECE_CNT,
            white_men / PIECE_CNT,
            white_kings / PIECE_CNT,
            black_man_row_sum / ADVANCEMENT,
            white_man_advancement / ADVANCEMENT,
            black_back / RANK_CNT,
            white_back / RANK_CNT,
            center_control / float(center_size),
            total_pieces / TOTAL_PIECES,
            1.0,
        ],
        dtype=np.float64,
    )
    if phi.shape != (FEATURE_DIM,):
        raise RuntimeError("feature dimension mismatch")
    return phi
