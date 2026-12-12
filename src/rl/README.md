# rl-agent

Checkers RL agents. Uses the sibling `checkers` engine for rules and search.

Layout:

- `rl_agents/agent.py` - shared `Agent` / `LearningAgent` protocols for `play_game`
- `rl_agents/shared/` - checkpoint helpers, `BaseTrainConfig`, `run_self_play`,
  and `evaluate_vs_random`
- `rl_agents/td/` - TD(lambda): features, linear value, learner, agent, config,
  training
- `rl_agents/dqn/` - DQN: encoding, network, replay, agent, config, training

## Setup

From the repository root:

```bash
pip install -e ./src/rl

# or if you have uv, for faster install:
uv pip install -e ./src/rl

export PYTHONPATH="$(pwd)/src:$(pwd)/src/rl:${PYTHONPATH}"
```

`checkers` is imported from `src/`. Keep `src` and `src/rl` on `PYTHONPATH`.

## Train TD(lambda)

```bash
td-lambda-train
# or
python -m rl_agents.td.train
# or
python src/tools/train_td.py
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
