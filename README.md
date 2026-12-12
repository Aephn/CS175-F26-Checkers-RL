# CS175 Checkers RL

American checkers agents trained with TD(lambda) and DQN. Source code is in `src/`. Saved models are in `checkpoints/`, and the evaluation figures are in `artifacts/`. `external/raven-checkers/` is the pinned Raven engine.

Run commands from the repository root:

```bash
pip install -e ./src/rl

# or if you have uv (which I recommend!) for faster pkg install:
uv pip install -e ./src/rl

export PYTHONPATH="$(pwd)/src:$(pwd)/src/rl:${PYTHONPATH}"

python src/tools/train_td.py
python src/tools/train_dqn.py
```

## Project

- `ENGINE_CONTRACT.md` — Board, move, and search rules the learning code depends on.
- `project.ipynb` — Notebook that shows how to train and displays the saved eval graphs.
- `project.html` — HTML export of `project.ipynb` with those outputs.
- `src/main.py` — Empty placeholder; training starts from `src/tools/`.

## Checkers

- `src/checkers/__init__.py` — American checkers engine package.
- `src/checkers/board.py` — Board representation, coordinates, encoding, and ASCII display.
- `src/checkers/evaluation.py` — Paired-opening evaluation for any two agents.
- `src/checkers/game.py` — Game loop that plays two agents and records the result.
- `src/checkers/moves.py` — Legal moves, forced multi-jumps, and applying a move.
- `src/checkers/openings.py` — The 156 official three-move openings **(The "dataset" we use for evals)**
- `src/checkers/openspiel.py` — Optional OpenSpiel random and MCTS opponents.
- `src/checkers/raven.py` — Optional Raven alpha-beta opponent in a subprocess.
- `src/checkers/rules.py` — Wins, repetition, the no-capture clock, and the ply cap.
- `src/checkers/search.py` — Deterministic alpha-beta search and material evaluation.
- `src/checkers/visualize.py` — SVG board snapshots and self-contained HTML replays.

## RL package

- `src/rl/README.md` — How to install the RL package and start a training run.
- `src/rl/TODO.md` — Scratch notes on evals, baselines, and reward ideas.
- `src/rl/pyproject.toml` — Package name, dependencies, and the train console scripts.

## Shared agents

- `src/rl/rl_agents/__init__.py` — Exports the shared agent type and the TD training entry points.
- `src/rl/rl_agents/agent.py` — Callable agent interface used by the game loop.
- `src/rl/rl_agents/shared/__init__.py` — Shared checkpoint helpers and the self-play loop.
- `src/rl/rl_agents/shared/checkpoints.py` — Writes and loads `episode_<n>` checkpoint folders.
- `src/rl/rl_agents/shared/self_play.py` — Self-play loop, shared training settings, and a random opponent.

## DQN

- `src/rl/rl_agents/dqn/__init__.py` — Exports the DQN network, agent, config, and trainer.
- `src/rl/rl_agents/dqn/agent.py` — DQN agent that scores legal afterstates and plays the best one.
- `src/rl/rl_agents/dqn/learner.py` — Replay buffer and DQN gradient updates.
- `src/rl/rl_agents/dqn/model.py` — Board encoding, Q-network, and DQN checkpoint save/load.
- `src/rl/rl_agents/dqn/train.py` — Self-play training loop for the DQN agent.
- `src/rl/rl_agents/dqn/train_config.py` — Hyperparameters for a DQN self-play run.

## TD

- `src/rl/rl_agents/td/__init__.py` — Exports the TD(lambda) value function, agent, config, and trainer.
- `src/rl/rl_agents/td/agent.py` — TD(lambda) agent that searches with a learned value function.
- `src/rl/rl_agents/td/learner.py` — TD(lambda) eligibility-trace updates for the linear value function.
- `src/rl/rl_agents/td/model.py` — Hand-built features, linear value function, and TD checkpoints.
- `src/rl/rl_agents/td/train.py` — Self-play training loop for the TD(lambda) agent.
- `src/rl/rl_agents/td/train_config.py` — Hyperparameters for a TD(lambda) self-play run.

## Evals

- `src/rl/evals/data.py` — Plays each checkpoint against the eval suites and writes stats.
- `src/rl/evals/plot.py` — Turns those stats into win-rate and game-length graphs.

## Tests

- `src/tests/__init__.py` — Test package for the checkers engine.
- `src/tests/test_board.py` — Tests board coordinates, encoding, and the starting position.
- `src/tests/test_evaluation.py` — Tests paired-opening evaluation of two agents.
- `src/tests/test_game.py` — Tests the game loop, winners, and recorded moves.
- `src/tests/test_moves.py` — Tests legal moves, forced captures, and applying a move.
- `src/tests/test_openings.py` — Tests the three-move opening book.
- `src/tests/test_openspiel.py` — Tests the optional OpenSpiel opponent adapter.
- `src/tests/test_perft.py` — Checks move-generator counts at depths 1 through 4.
- `src/tests/test_raven.py` — Tests the Raven subprocess adapter.
- `src/tests/test_rules.py` — Tests wins, repetition, the no-capture clock, and the ply cap.
- `src/tests/test_search.py` — Tests alpha-beta search and material evaluation.
- `src/tests/test_visualize.py` — Tests SVG snapshots and HTML game replays.
- `src/rl/tests/test_dqn.py` — Unit tests for DQN encoding, replay, targets, and training.
- `src/rl/tests/test_shared.py` — Tests for checkpoints and the shared self-play loop.
- `src/rl/tests/test_td_lambda.py` — Unit tests for TD(lambda) features, updates, and checkpoints.

## Tools

- `src/tools/crosscheck_openspiel.py` — Compares this engine's legal moves with OpenSpiel.
- `src/tools/crosscheck_raven.py` — Compares reachable moves with a Raven checkout.
- `src/tools/demo_board.py` — Plays in the terminal or writes an HTML replay.
- `src/tools/evaluate_openspiel.py` — Scores alpha-beta against an OpenSpiel opponent.
- `src/tools/evaluate_raven.py` — Scores alpha-beta against Raven's alpha-beta search.
- `src/tools/play_agent_vs_agent.py` — Plays two saved TD or DQN checkpoints against each other.
- `src/tools/raven_worker.py` — JSON bridge that runs Raven in a separate process.
- `src/tools/train_dqn.py` — Trains a DQN agent with self-play and writes checkpoints.
- `src/tools/train_td.py` — Trains a TD(lambda) agent with self-play and writes checkpoints.
- `src/tools/train_td_vs_raven.py` — Trains TD(lambda) against Raven, switching colors each episode.
- `src/tools/visual_board.py` — Tkinter board for clicking through a game.