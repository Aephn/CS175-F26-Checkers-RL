"""Train a TD(lambda) agent with self-play.

Run from the repo root: ``python src/tools/train_td.py``
Hyperparameters live in ``rl_agents/td/train_config.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "rl"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from rl_agents.td import TrainConfig, train_self_play


def main() -> None:
    # 10k episodes, save every 500. Defaults are in train_config.py.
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
