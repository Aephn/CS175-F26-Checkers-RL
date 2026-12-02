"""Self-play training driver for the TD(lambda) agent.

Creates a shared live ``TDAgent`` for both seats, plays games from the initial
board via ``play_game``, applies the terminal TD update after each game, and
saves checkpoints at configured milestones plus the final episode.

This is the orchestration layer: it wires config, value init, the agent, the
engine game loop, and checkpoint I/O. It does not implement features, TD math,
or search itself. Also exposes a CLI entry point (``td-lambda-train`` /
``python -m rl_agents.td.train``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from checkers.game import play_game

from rl_agents.td.agent import TDAgent
from rl_agents.td.checkpoints import save_checkpoint, build_checkpoint_path
from rl_agents.td.train_config import TrainConfig
from rl_agents.td.linear_value import LinearValueFunction


def train_self_play(config: TrainConfig | None = None) -> LinearValueFunction:
    """Run self-play and return the trained value function.

    config: hyperparameters for this run. ``None`` uses ``TrainConfig()``.
    A checkpoint is written at each milestone and after the final episode.
    """
    cfg = config if config is not None else TrainConfig()
    if cfg.max_plies < 1:
        raise ValueError("max_plies must be at least 1 for training")

    rng = np.random.default_rng(cfg.seed)
    value_func = LinearValueFunction.random(rng, scale=cfg.weight_init_scale)
    agent = TDAgent(
        value_func,
        depth=cfg.depth,
        learning=True,
        alpha=cfg.alpha,
        lambda_=cfg.lambda_,
        gamma=cfg.gamma,
    )

    milestone_set = {m for m in cfg.milestones if m <= cfg.episode_cap}
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    saved_episodes: set[int] = set()

    for episode in range(1, cfg.episode_cap + 1):
        agent.reset_episode_state()
        try:
            result = play_game(
                agent,
                agent,
                opening=None,
                max_plies=cfg.max_plies,
            )
        except Exception:
            agent.reset_episode_state()
            raise

        winner = result["winner"]
        if type(winner) is not int:
            raise RuntimeError("play_game winner must be an int")
        agent.finish_episode(float(winner))

        should_save = episode in milestone_set or episode == cfg.episode_cap
        if should_save and episode not in saved_episodes:
            save_checkpoint(
                build_checkpoint_path(cfg.checkpoint_dir, episode),
                value_func=value_func,
                episode=episode,
                depth=cfg.depth,
                alpha=cfg.alpha,
                lambda_=cfg.lambda_,
                gamma=cfg.gamma,
                seed=cfg.seed,
            )
            saved_episodes.add(episode)
            print(
                f"episode={episode} winner={winner} "
                f"||w||={float(np.linalg.norm(value_func.w)):.6f} saved",
                flush=True,
            )
        elif episode % 100 == 0:
            print(
                f"episode={episode} winner={winner} "
                f"||w||={float(np.linalg.norm(value_func.w)):.6f}",
                flush=True,
            )

    return value_func


def main(argv: list[str] | None = None) -> None:
    """Parse CLI overrides and start a self-play run.

    argv: arguments to parse, excluding the program name. ``None`` reads the
    process command line.
    """
    parser = argparse.ArgumentParser(description="Train TD(lambda) Checkers self-play")
    parser.add_argument("--episodes", type=int, default=TrainConfig.episode_cap)
    parser.add_argument("--depth", type=int, default=TrainConfig.depth)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=TrainConfig().checkpoint_dir,
    )
    parser.add_argument("--alpha", type=float, default=TrainConfig.alpha)
    parser.add_argument(
        "--lambda", dest="lambda_", type=float, default=TrainConfig.lambda_
    )
    parser.add_argument("--gamma", type=float, default=TrainConfig.gamma)
    args = parser.parse_args(argv)

    config = TrainConfig(
        episode_cap=args.episodes,
        depth=args.depth,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        alpha=args.alpha,
        lambda_=args.lambda_,
        gamma=args.gamma,
    )
    train_self_play(config)


if __name__ == "__main__":
    main()
