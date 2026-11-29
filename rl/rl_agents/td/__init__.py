"""TD(lambda) Checkers agent architecture."""

from rl_agent.td.agent import TDAgent
from rl_agent.td.config import TrainConfig
from rl_agent.td.linear_value import LinearValue
from rl_agent.td.train import train_self_play

__all__ = ["TDAgent", "TrainConfig", "LinearValue", "train_self_play"]
