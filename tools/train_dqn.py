"""Example: train an afterstate DQN Checkers agent with self-play.

Run from the repository root:

    pip install -e "./rl[dqn]"
    export PYTHONPATH="$(pwd):$(pwd)/rl:${PYTHONPATH}"
    python examples/train_dqn.py

Edit DQNConfig (or the constants in rl_agents/dqn/train_config.py) to change
episodes, network size, exploration, and other hyperparameters.
"""

from __future__ import annotations

from pathlib import Path

from rl_agents.dqn import DQNConfig, train_self_play


def main() -> None:
    # Short smoke run. For a full run, omit the overrides so the defaults in
    # train_config.py apply (currently 10_000 episodes).
    config = DQNConfig(
        episode_cap=10000,
        milestones=[i * 500 for i in range(1, 20)],
        eps_decay_plies=50_000,
        eval_every=100,
        seed=0,
        checkpoint_dir=Path("checkpoints/dqn_demo"),
    )
    train_self_play(config)
    print(f"done. checkpoints under: {config.checkpoint_dir}")


if __name__ == "__main__":
    main()
