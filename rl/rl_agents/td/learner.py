"""Online TD(lambda) weight updates for the linear value function.

Owns the eligibility trace vector ``z`` and applies the locked update rule to
``LinearValueFunction.w`` in place:

1. ``delta = r + gamma * V(s') - V(s)`` (terminal uses ``V(terminal) = 0``)
2. ``z = gamma * lambda * z + phi(s)``
3. ``w = w + alpha * delta * z``

``TDAgent`` calls ``step`` between non-terminal plies and ``terminal_step``
after ``play_game`` returns a winner. This module does not choose moves; it
only trains the weights that the value function and alpha-beta leaves use.
"""

from __future__ import annotations

import numpy as np

from rl_agents.td.features import FEATURE_DIM
from rl_agents.td.linear_value import LinearValueFunction


class TDLambdaUpdater:
    """Mutates ``value_func.w`` in place with accumulating traces."""

    def __init__(
        self,
        value_func: LinearValueFunction,
        alpha: float,
        lambda_: float,
        gamma: float,
    ) -> None:
        """Bind a value function and the three TD rates.

        value_func: weights updated in place. Traces start at zero.
        alpha: step size in ``w = w + alpha * delta * z``.
        lambda_: eligibility-trace decay in ``z = gamma * lambda * z + phi``.
        gamma: discount on the next state's value and on the trace.
        """
        if alpha < 0 or lambda_ < 0 or gamma < 0:
            raise ValueError("alpha, lambda_, and gamma must be non-negative")
        self.value_func = value_func
        self.alpha = float(alpha)
        self.lambda_ = float(lambda_)
        self.gamma = float(gamma)
        self.z = np.zeros(FEATURE_DIM, dtype=np.float64)

    def reset_traces(self) -> None:
        """Zero the eligibility trace. Weights stay as they are."""
        self.z.fill(0.0)

    def step(self, phi_s: np.ndarray, v_s: float, v_sp: float, reward: float) -> None:
        """Non-terminal update: delta = r + gamma * V(s') - V(s).

        phi_s: features of the state just left, phi(s).
        v_s: V(s) before this update.
        v_sp: V(s'), value of the state just reached.
        reward: immediate reward r. Moves between plies pass 0.
        """
        self._update(phi_s=phi_s, delta=reward + self.gamma * v_sp - v_s)

    def terminal_step(self, phi_s: np.ndarray, v_s: float, reward: float) -> None:
        """Terminal update with V(terminal) := 0: delta = R - V(s).

        phi_s: features of the last state before the game ended.
        v_s: V(s) of that state.
        reward: terminal return R. ``1`` Black win, ``-1`` White win, ``0`` draw.
        """
        self._update(phi_s=phi_s, delta=reward - v_s)

    def _update(self, phi_s: np.ndarray, delta: float) -> None:
        """Decay the trace by phi(s), then step the weights by alpha * delta * z.

        phi_s: features of the state being backed up. Shape ``(FEATURE_DIM,)``.
        delta: TD error delta.
        """
        phi = np.asarray(phi_s, dtype=np.float64)
        if phi.shape != (FEATURE_DIM,):
            raise ValueError(f"phi must have shape ({FEATURE_DIM},)")
        self.z = self.gamma * self.lambda_ * self.z + phi
        self.value_func.w = self.value_func.w + self.alpha * delta * self.z
        self.value_func.assert_finite()
