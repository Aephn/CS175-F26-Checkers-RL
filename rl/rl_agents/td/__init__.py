"""TD(lambda) Checkers agent architecture package.

Groups everything specific to the linear TD(lambda) + alpha-beta agent:
board features, the weight vector, online TD updates, the playable agent,
checkpoints, training config, and the self-play loop. Import from here when
you want the public TD API without reaching into individual modules.
"""

from rl_agents.td.agent import TDAgent
from rl_agents.td.train_config import TrainConfig
from rl_agents.td.linear_value import LinearValueFunction
from rl_agents.td.train import train_self_play

__all__ = ["TDAgent", "TrainConfig", "LinearValueFunction", "train_self_play"]
