"""Checkers RL agents package."""

from rl_agent.agent import Agent
from rl_agent.td import LinearValue, TDAgent, TrainConfig, train_self_play

__all__ = [
    "Agent",
    "TDAgent",
    "TrainConfig",
    "LinearValue",
    "train_self_play",
]
