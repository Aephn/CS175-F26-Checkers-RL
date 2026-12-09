"""Self-play training driver for the DQN agent.

Creates one shared live ``DQNAgent`` for both seats and hands it to the shared
``run_self_play`` loop, which plays games from the initial board, closes each
game's last transition with the result, and saves checkpoints at configured
milestones plus the final episode. Gradient steps happen online inside the
agent's per-ply calls (see ``DQNLearner.on_ply``).

This is the orchestration layer: it wires config, network, learner, agent, and
checkpoint I/O. It does not implement the encoding, target math, or move
scoring itself. Also exposes a CLI entry point (``dqn-train`` /
``python -m rl_agents.dqn.train``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rl_agents.shared.self_play import evaluate_vs_random, run_self_play
from rl_agents.dqn.agent import DQNAgent
from rl_agents.dqn.learner import DQNLearner
from rl_agents.dqn.model import QNetwork, save_checkpoint
from rl_agents.dqn.train_config import DQNConfig


def train_self_play(config: DQNConfig | None = None) -> QNetwork:
    """Run self-play and return the trained network.

    config: hyperparameters for this run. ``None`` uses ``DQNConfig()``.
    A checkpoint is written at each milestone and after the final episode.
    """
    cfg = config if config is not None else DQNConfig()

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = QNetwork(hidden_sizes=cfg.hidden_sizes)
    learner = DQNLearner(net, cfg, rng)
    agent = DQNAgent(net, learner=learner, rng=rng)

    def save(path: Path, episode: int) -> None:
        save_checkpoint(
            path, net=net, episode=episode, gamma=cfg.gamma, lr=cfg.lr, seed=cfg.seed
        )

    def describe(result: dict[str, object]) -> str:
        loss = "n/a" if learner.last_loss is None else f"{learner.last_loss:.5f}"
        return (
            f"plies={result['plies']} eps={learner.epsilon():.3f} "
            f"buffer={len(learner.buffer)} updates={learner.updates} loss={loss}"
        )

    def after_episode(episode: int) -> None:
        if not (cfg.eval_every and cfg.eval_games and episode % cfg.eval_every == 0):
            return
        frozen = DQNAgent(net, epsilon=0.0, rng=rng)  # no learner: never learns
        wins, draws, losses = evaluate_vs_random(frozen, cfg.eval_games, rng, cfg.max_plies)
        print(
            f"  eval vs random @ episode {episode}: "
            f"W={wins} D={draws} L={losses} ({cfg.eval_games} games)",
            flush=True,
        )

    run_self_play(
        agent, cfg, save=save, describe=describe, after_episode=after_episode
    )
    return net


def main(argv: list[str] | None = None) -> None:
    """Parse CLI overrides and start a self-play run.

    argv: arguments to parse, excluding the program name. ``None`` reads the
    process command line.
    """
    defaults = DQNConfig()
    parser = argparse.ArgumentParser(description="Train DQN Checkers self-play")
    parser.add_argument("--episodes", type=int, default=defaults.episode_cap)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.checkpoint_dir)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--eps-decay-plies", type=int, default=defaults.eps_decay_plies)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    args = parser.parse_args(argv)

    config = DQNConfig(
        episode_cap=args.episodes,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        eps_decay_plies=args.eps_decay_plies,
        eval_every=args.eval_every,
    )
    train_self_play(config)


if __name__ == "__main__":
    main()
