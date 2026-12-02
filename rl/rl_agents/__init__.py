"""Top-level package for Checkers reinforcement-learning agents.

Exports the shared ``Agent`` protocol plus the current TD(lambda) entry points
for convenience. Architecture-specific code lives in subpackages such as
``rl_agents.td`` (and later ``rl_agents.dqn``). Learning stays outside the
``checkers`` engine package.
"""

from rl_agents.agent import Agent
from rl_agents.td import LinearValueFunction, TDAgent, TrainConfig, train_self_play

__all__ = [
    "Agent",
    "TDAgent",
    "TrainConfig",
    "LinearValueFunction",
    "train_self_play",
]
