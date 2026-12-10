"""Example: train a TD(lambda) Checkers agent with self-play.

Run from the repository root:

    pip install -e ./rl
    export PYTHONPATH="$(pwd):$(pwd)/rl:${PYTHONPATH}"
    python examples/train_td.py

Edit TrainConfig (or the constants in rl_agents/td/config.py) to change
episodes, depth, and other hyperparameters.
"""

from __future__ import annotations

from pathlib import Path

from rl_agents.td import TrainConfig, train_self_play


def main() -> None:
    # Short smoke run. For a full run, omit episode_cap / milestones overrides
    # so config.py defaults apply (currently 12_000 episodes).
    config = TrainConfig(
        episode_cap=10000,
        milestones=[i * 500 for i in range(1, 20)],
        depth=3,
        seed=0,
        checkpoint_dir=Path("checkpoints/td_lambda_demo"),
    )
    value = train_self_play(config)
    print(f"done. final ||w|| = {(value.w**2).sum() ** 0.5:.6f}")
    print(f"checkpoints under: {config.checkpoint_dir}")


if __name__ == "__main__":
    main()
