# rl-agent

Checkers RL agents. Uses the sibling `checkers` engine for rules and search.

Layout:

- `rl_agent/agent.py` — shared `Agent` protocol for `play_game`
- `rl_agent/td/` — TD(λ) architecture (features, value, learner, agent, train)
- Future architectures (e.g. DQN) should get their own sibling package under `rl_agent/`

## Setup

From the repository root:

```bash
pip install -e ./rl-agent
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

`checkers` is imported from the repository root. Keep the repo root on `PYTHONPATH`.

## Train TD(λ)

```bash
td-lambda-train
# or
python -m rl_agent.td.train
```

Checkpoints write under `checkpoints/td_lambda/` by default.

## Match two frozen agents

```python
from checkers.game import play_game
from rl_agent.td import TDAgent

black = TDAgent.from_checkpoint("checkpoints/td_lambda/episode_5000", learning=False)
white = TDAgent.from_checkpoint("checkpoints/td_lambda/episode_2000", learning=False)
result = play_game(black, white)
print(result["winner"], result["plies"])
```
