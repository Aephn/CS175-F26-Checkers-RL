# rl-agent

Checkers RL agents. Uses the sibling `checkers` engine for rules and search.

Layout:

- `rl_agents/agent.py` - shared `Agent` / `LearningAgent` protocols for `play_game`
- `rl_agents/shared/` - code shared by every architecture: checkpoint helpers
  (atomic write, metadata validation), `BaseTrainConfig`, the `run_self_play`
  loop, and a random-baseline `evaluate_vs_random`
- `rl_agents/td/` - TD(lambda) architecture: `model.py` (features, linear value,
  checkpoints), `learner.py`, `agent.py`, `train_config.py`, `train.py`
- `rl_agents/dqn/` - afterstate DQN architecture:
  `model.py` (encoding, network, checkpoints), `learner.py` (replay, targets),
  `agent.py`, `train_config.py`, `train.py`
- Future architectures get their own sibling package with the same shape and
  build on `rl_agents/shared/`

## Setup

From the repository root:

```bash
pip install -e ./rl

# or if you have uv, for faster install:
uv pip install -e ./rl

export PYTHONPATH="$(pwd):$(pwd)/rl:${PYTHONPATH}"
```

`checkers` is imported from the repository root. Keep the repo root on `PYTHONPATH`.

## Train TD(lambda)

```bash
td-lambda-train
# or
python -m rl_agents.td.train
# or
python examples/train_td.py
```

Checkpoints write under `checkpoints/td_lambda/` by default.

## Match two frozen agents

```python
from checkers.game import play_game
from rl_agents.td import TDAgent

black = TDAgent.from_checkpoint("checkpoints/td_lambda/episode_5000", learning=False)
white = TDAgent.from_checkpoint("checkpoints/td_lambda/episode_2000", learning=False)
result = play_game(black, white)
print(result["winner"], result["plies"])
```
