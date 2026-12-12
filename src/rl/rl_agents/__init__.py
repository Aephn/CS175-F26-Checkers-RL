"""Checkers RL agents. TD and DQN live in ``rl_agents.td`` and ``rl_agents.dqn``."""

from rl_agents.agent import Agent
from rl_agents.td import LinearValueFunction, TDAgent, TrainConfig, train_self_play

__all__ = [
    "Agent",
    "TDAgent",
    "TrainConfig",
    "LinearValueFunction",
    "train_self_play",
]
