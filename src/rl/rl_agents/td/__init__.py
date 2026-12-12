"""TD(lambda) agent: features, updates, training config, and self-play."""

from rl_agents.td.agent import TDAgent
from rl_agents.td.train_config import TrainConfig
from rl_agents.td.model import LinearValueFunction
from rl_agents.td.train import train_self_play

__all__ = ["TDAgent", "TrainConfig", "LinearValueFunction", "train_self_play"]
