"""Afterstate DQN Checkers agent architecture package.

Groups everything specific to the DQN agent: ``model`` (side-to-move encoding,
afterstate value network, checkpoints), ``learner`` (replay buffer, target
network, Double-DQN targets), the playable agent, training config, and the
self-play entry point. Requires PyTorch (``pip install -e "./rl[dqn]"``); it is not
imported by ``rl_agents`` itself so the TD agent works without it.
"""

from rl_agents.dqn.agent import DQNAgent
from rl_agents.dqn.learner import DQNLearner
from rl_agents.dqn.model import QNetwork
from rl_agents.dqn.train import train_self_play
from rl_agents.dqn.train_config import DQNConfig

__all__ = ["DQNAgent", "DQNConfig", "DQNLearner", "QNetwork", "train_self_play"]
