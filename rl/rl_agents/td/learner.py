"""Online TD(lambda) updates with accumulating eligibility traces."""

from __future__ import annotations

import numpy as np

from rl_agent.td.features import FEATURE_DIM
from rl_agent.td.linear_value import LinearValue


class TDLambdaUpdater:
    """Mutates ``value.w`` in place with accumulating traces."""

    def __init__(
        self,
        value: LinearValue,
        alpha: float,
        lambda_: float,
        gamma: float,
    ) -> None:
        if alpha < 0 or lambda_ < 0 or gamma < 0:
            raise ValueError("alpha, lambda_, and gamma must be non-negative")
        self.value = value
        self.alpha = float(alpha)
        self.lambda_ = float(lambda_)
        self.gamma = float(gamma)
        self.z = np.zeros(FEATURE_DIM, dtype=np.float64)

    def reset_traces(self) -> None:
        self.z.fill(0.0)

    def step(self, phi_s: np.ndarray, v_s: float, v_sp: float, reward: float) -> None:
        """Non-terminal update: δ = r + γ V(s') − V(s)."""
        self._update(phi_s=phi_s, delta=reward + self.gamma * v_sp - v_s)

    def terminal_step(self, phi_s: np.ndarray, v_s: float, reward: float) -> None:
        """Terminal update with V(terminal) := 0: δ = R − V(s)."""
        self._update(phi_s=phi_s, delta=reward - v_s)

    def _update(self, phi_s: np.ndarray, delta: float) -> None:
        phi = np.asarray(phi_s, dtype=np.float64)
        if phi.shape != (FEATURE_DIM,):
            raise ValueError(f"phi must have shape ({FEATURE_DIM},)")
        self.z = self.gamma * self.lambda_ * self.z + phi
        self.value.w = self.value.w + self.alpha * delta * self.z
        self.value.assert_finite()
