"""Train a DQN agent with self-play.

Run from the repo root: ``python src/tools/train_dqn.py``
Hyperparameters live in ``rl_agents/dqn/train_config.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "rl"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from rl_agents.dqn import DQNConfig, train_self_play


def main() -> None:
    # 10k episodes, save every 500. Defaults are in train_config.py.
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
