"""TD(lambda) Checkers agent architecture package.

Groups everything specific to the linear TD(lambda) + alpha-beta agent:
``model`` (board features, the weight vector, checkpoints), online TD updates,
the playable agent, training config, and the self-play entry point. Import
from here when you want the public TD API without reaching into individual
modules.
"""

from rl_agents.td.agent import TDAgent
from rl_agents.td.train_config import TrainConfig
from rl_agents.td.model import LinearValueFunction
from rl_agents.td.train import train_self_play

__all__ = ["TDAgent", "TrainConfig", "LinearValueFunction", "train_self_play"]
