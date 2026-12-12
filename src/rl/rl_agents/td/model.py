"""Hand-built features, a linear value function, and TD checkpoints.

Bump ``FEATURE_SCHEMA_ID`` when the feature layout changes, or an old
checkpoint will load into the wrong shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from checkers.board import (
    BLACK_KING,
    BLACK_MAN,
    WHITE_KING,
    WHITE_MAN,
    rc_to_square,
    square_to_rc,
)
from rl_agents.shared.checkpoints import (
    check_meta,
    read_checkpoint,
    write_checkpoint,
)

# NOTE: MAKE SURE TO UPDATE THIS WHEN THE FEATURES CHANGE!!!
FEATURE_SCHEMA_ID = "td_linear_v1"
FEATURE_DIM = 11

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

WEIGHTS_NAME = "weights.npy"


def feature_vector(board: list[int]) -> np.ndarray:
    """Return the normalized feature vector phi(board).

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


class LinearValueFunction:
    """Holds weights and evaluates boards for alpha-beta leaves."""

    def __init__(self, weights: np.ndarray) -> None:
        """Store a weight vector of shape ``(FEATURE_DIM,)``."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (FEATURE_DIM,):
            raise ValueError(f"weights must have shape ({FEATURE_DIM},)")
        self.w = w
        self.feature_schema_id = FEATURE_SCHEMA_ID

    @classmethod
    def random(cls, rng: np.random.Generator, scale: float = 0.01) -> LinearValueFunction:
        """Draw initial weights from a normal distribution centered at 0."""
        if scale < 0:
            raise ValueError("scale must be non-negative")
        weights = rng.normal(loc=0.0, scale=scale, size=FEATURE_DIM)
        return cls(weights)

    def features(self, board: list[int]) -> np.ndarray:
        """Return phi(board)."""
        return feature_vector(board)

    def value_from_phi(self, phi: np.ndarray) -> float:
        """Return ``w * phi``."""
        return float(self.w @ phi)

    def __call__(self, board: list[int]) -> float:
        """Return V(board) = ``w * phi(board)``."""
        return self.value_from_phi(feature_vector(board))

    def evaluate(self, board: list[int]) -> float:
        """Alpha-beta leaf evaluator. Same value as ``__call__``."""
        return self(board)

    def assert_finite(self) -> None:
        """Raise if any weight is NaN or infinite."""
        if not np.isfinite(self.w).all():
            raise RuntimeError("value weights are not finite")


def save_checkpoint(
    directory: Path | str,
    *,
    value_func: LinearValueFunction,
    episode: int,
    depth: int,
    alpha: float,
    lambda_: float,
    gamma: float,
    seed: int,
) -> Path:
    """Write ``weights.npy`` and ``meta.json``. Returns the checkpoint directory."""
    meta: dict[str, Any] = {
        "episode": episode,
        "depth": depth,
        "alpha": alpha,
        "lambda": lambda_,
        "gamma": gamma,
        "seed": seed,
        "feature_schema_id": value_func.feature_schema_id,
        "feature_dim": int(value_func.w.shape[0]),
        "weight_norm": float(np.linalg.norm(value_func.w)),
    }

    def write_weights(path: Path) -> None:
        # Write through a handle so numpy does not append ".npy" to the temp name.
        with path.open("wb") as handle:
            np.save(handle, value_func.w)

    return write_checkpoint(
        directory, weights_name=WEIGHTS_NAME, write_weights=write_weights, meta=meta
    )


def load_checkpoint(
    directory: Path | str,
) -> tuple[LinearValueFunction, dict[str, Any]]:
    """Load weights and metadata. Raises if the feature schema does not match."""
    weights_path, meta = read_checkpoint(directory, weights_name=WEIGHTS_NAME)
    # prevent models from being loaded with the wrong feature schema...
    check_meta(meta, feature_schema_id=FEATURE_SCHEMA_ID, feature_dim=FEATURE_DIM)

    value_func = LinearValueFunction(np.load(weights_path))
    value_func.assert_finite()
    return value_func, meta
