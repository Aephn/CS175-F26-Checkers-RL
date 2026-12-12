"""Train a TD(lambda) agent with self-play. Also ``python -m rl_agents.td.train``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rl_agents.shared.self_play import run_self_play
from rl_agents.td.agent import TDAgent
from rl_agents.td.model import LinearValueFunction, load_checkpoint, save_checkpoint
from rl_agents.td.train_config import TrainConfig, WR_PCT_CALC_GAMES


def train_self_play(config: TrainConfig | None = None) -> LinearValueFunction:
    """Run self-play and return the trained value function."""
    cfg = config if config is not None else TrainConfig()
    if cfg.max_plies < 1:
        raise ValueError("max_plies must be at least 1 for training")

    rng = np.random.default_rng(cfg.seed)
    if cfg.resume_from is not None:
        value_func, _meta = load_checkpoint(cfg.resume_from)
    else:
        value_func = LinearValueFunction.random(rng, scale=cfg.weight_init_scale)
    agent = TDAgent(
        value_func,
        depth=cfg.depth,
        learning=True,
        alpha=cfg.alpha,
        lambda_=cfg.lambda_,
        gamma=cfg.gamma,
        epsilon=cfg.epsilon,
        rng=rng,
    )

    def save(path: Path, episode: int) -> None:
        save_checkpoint(
            path,
            value_func=value_func,
            episode=episode,
            depth=cfg.depth,
            alpha=cfg.alpha,
            lambda_=cfg.lambda_,
            gamma=cfg.gamma,
            seed=cfg.seed,
        )

    def describe(_result: dict[str, object]) -> str:
        return f"||w||={float(np.linalg.norm(value_func.w)):.6f}"

    run_self_play(agent, cfg, save=save, describe=describe)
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
    parser.add_argument("--epsilon", type=float, default=TrainConfig.epsilon)
    args = parser.parse_args(argv)

    config = TrainConfig(
        episode_cap=args.episodes,
        depth=args.depth,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        alpha=args.alpha,
        lambda_=args.lambda_,
        gamma=args.gamma,
        epsilon=args.epsilon,
    )
    train_self_play(config)


if __name__ == "__main__":
    main()
