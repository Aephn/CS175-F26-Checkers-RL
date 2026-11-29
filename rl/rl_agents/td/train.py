"""Self-play training loop for the TD(lambda) agent."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from checkers.game import play_game

from rl_agent.td.agent import TDAgent
from rl_agent.td.checkpoints import save_checkpoint
from rl_agent.td.config import TrainConfig
from rl_agent.td.linear_value import LinearValue


def _checkpoint_path(root: Path, episode: int) -> Path:
    return root / f"episode_{episode}"


def train_self_play(config: TrainConfig | None = None) -> LinearValue:
    """Run self-play for ``config.episode_cap`` episodes and save milestones."""
    cfg = config if config is not None else TrainConfig()
    if cfg.max_plies < 1:
        raise ValueError("max_plies must be at least 1 for training")

    rng = np.random.default_rng(cfg.seed)
    value = LinearValue.random(rng, scale=cfg.weight_init_scale)
    agent = TDAgent(
        value,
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
                _checkpoint_path(cfg.checkpoint_dir, episode),
                value=value,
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
                f"||w||={float(np.linalg.norm(value.w)):.6f} saved",
                flush=True,
            )
        elif episode % 100 == 0:
            print(
                f"episode={episode} winner={winner} "
                f"||w||={float(np.linalg.norm(value.w)):.6f}",
                flush=True,
            )

    return value


def main(argv: list[str] | None = None) -> None:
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
    parser.add_argument("--lambda", dest="lambda_", type=float, default=TrainConfig.lambda_)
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
