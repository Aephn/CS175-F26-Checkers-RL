"""Linear value function trained by TD(lambda): ``V(board) = w * phi(board)``.

Holds the weight vector ``w`` that learning updates. Scores any board by
extracting features and taking the dot product. ``evaluate`` is the callable
passed into engine ``alpha_beta`` as the leaf evaluator, so search and TD
share the same Black-relative value convention.

Random initialization seeds early self-play; checkpoints persist and restore
``w``. Non-finite weights abort training so a diverged run fails loudly.
"""

from __future__ import annotations

import numpy as np

from rl_agents.td.features import FEATURE_DIM, FEATURE_SCHEMA_ID, feature_vector


class LinearValueFunction:
    """Holds weights and evaluates boards for alpha-beta leaves."""

    def __init__(self, weights: np.ndarray) -> None:
        """Store a weight vector.

        weights: ``w`` with shape ``(FEATURE_DIM,)``. Stored as float64.
        """
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (FEATURE_DIM,):
            raise ValueError(f"weights must have shape ({FEATURE_DIM},)")
        self.w = w
        self.feature_schema_id = FEATURE_SCHEMA_ID

    @classmethod
    def random(cls, rng: np.random.Generator, scale: float = 0.01) -> LinearValueFunction:
        """Draw initial weights from a normal distribution centered at 0.

        rng: NumPy generator. A seeded generator makes the draw repeatable.
        scale: standard deviation of each weight. Must be non-negative.
        """
        if scale < 0:
            raise ValueError("scale must be non-negative")
        weights = rng.normal(loc=0.0, scale=scale, size=FEATURE_DIM)
        return cls(weights)

    def features(self, board: list[int]) -> np.ndarray:
        """Return phi(board).

        board: position as the engine's 32-int piece list.
        """
        return feature_vector(board)

    def value_from_phi(self, phi: np.ndarray) -> float:
        """Return ``w * phi``.

        phi: feature vector with shape ``(FEATURE_DIM,)``.
        """
        return float(self.w @ phi)

    def __call__(self, board: list[int]) -> float:
        """Return V(board) = ``w * phi(board)``.

        board: position as the engine's 32-int piece list.
        """
        return self.value_from_phi(feature_vector(board))

    def evaluate(self, board: list[int]) -> float:
        """Alpha-beta leaf evaluator. Same value as ``__call__``.

        board: position as the engine's 32-int piece list.
        """
        return self(board)

    def assert_finite(self) -> None:
        """Raise if any weight is NaN or infinite."""
        if not np.isfinite(self.w).all():
            raise RuntimeError("value weights are not finite")
