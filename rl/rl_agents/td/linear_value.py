"""Linear Black-relative value function V(board) = w · φ(board)."""

from __future__ import annotations

import numpy as np

from rl_agent.td.features import FEATURE_DIM, FEATURE_SCHEMA_ID, feature_vector


class LinearValue:
    """Holds weights and evaluates boards for alpha-beta leaves."""

    def __init__(self, weights: np.ndarray) -> None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (FEATURE_DIM,):
            raise ValueError(f"weights must have shape ({FEATURE_DIM},)")
        self.w = w
        self.feature_schema_id = FEATURE_SCHEMA_ID

    @classmethod
    def random(cls, rng: np.random.Generator, scale: float = 0.01) -> LinearValue:
        if scale < 0:
            raise ValueError("scale must be non-negative")
        weights = rng.normal(loc=0.0, scale=scale, size=FEATURE_DIM)
        return cls(weights)

    def features(self, board: list[int]) -> np.ndarray:
        return feature_vector(board)

    def value_from_phi(self, phi: np.ndarray) -> float:
        return float(self.w @ phi)

    def __call__(self, board: list[int]) -> float:
        return self.value_from_phi(feature_vector(board))

    def evaluate(self, board: list[int]) -> float:
        """Alpha-beta leaf evaluator. Same as ``__call__``."""
        return self(board)

    def assert_finite(self) -> None:
        if not np.isfinite(self.w).all():
            raise RuntimeError("value weights are not finite")
