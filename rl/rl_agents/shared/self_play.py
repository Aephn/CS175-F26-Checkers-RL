"""Shared self-play scaffolding: base config, training loop, random baseline.

``BaseTrainConfig`` holds the settings every architecture shares (episode cap,
milestones, discount, seed, ply cap, checkpoint folder) and their validation;
each architecture subclasses it to add its own hyperparameters.

``run_self_play`` is the loop both TD and DQN use: one shared live agent plays
both seats via ``play_game``, the result closes the game, checkpoints are
saved at milestones plus the final episode, and progress is logged. The
architecture supplies only what differs through callbacks. ``random_player``
and ``evaluate_vs_random`` give a quick sanity baseline for any ``Agent``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable

import numpy as np

from checkers.game import play_game
from checkers.moves import Move, legal_moves
from rl_agents.agent import Agent, LearningAgent
from rl_agents.shared.checkpoints import build_checkpoint_path

LOG_EVERY = 100  # episodes between progress lines


@dataclass(frozen=True)
class BaseTrainConfig:
    """Settings shared by every architecture's self-play run."""

    episode_cap: int = 10_000
    milestones: tuple[int, ...] = ()
    gamma: float = 1.0
    seed: int = 0
    max_plies: int = 200
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints/run"))
    start_episode: int = 0  # episodes already completed; training resumes after it

    def __post_init__(self) -> None:
        if type(self.start_episode) is not int or not (
            0 <= self.start_episode < self.episode_cap
        ):
            raise ValueError("start_episode must be an int in [0, episode_cap)")
        # Invariant checks to make sure the config is valid
        if type(self.episode_cap) is not int or self.episode_cap < 1:
            raise ValueError("episode_cap must be a positive integer")
        if type(self.max_plies) is not int or self.max_plies < 1:
            raise ValueError("max_plies must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for milestone in self.milestones:
            if type(milestone) is not int or milestone < 1:
                raise ValueError("milestones must be positive integers")


def run_self_play(
    agent: LearningAgent,
    cfg: BaseTrainConfig,
    *,
    save: Callable[[Path, int], None],
    describe: Callable[[dict[str, object]], str],
    after_episode: Callable[[int], None] | None = None,
) -> None:
    """Play ``cfg.episode_cap`` self-play games with one shared live agent.

    agent: live agent used as both Black and White.
    cfg: shared run settings.
    save: ``save(path, episode)`` writes a checkpoint; called at each
        milestone and after the final episode.
    describe: ``describe(result)`` returns the architecture-specific part of a
        progress line, given the ``play_game`` result.
    after_episode: optional ``after_episode(episode)`` hook run after every
        episode, such as a periodic evaluation.
    """
    milestone_set = {m for m in cfg.milestones if m <= cfg.episode_cap}
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for episode in range(cfg.start_episode + 1, cfg.episode_cap + 1):
        agent.reset_episode_state()
        try:
            result = play_game(agent, agent, opening=None, max_plies=cfg.max_plies)
        except Exception:
            agent.reset_episode_state()
            raise

        winner = result["winner"]
        if type(winner) is not int:
            raise RuntimeError("play_game winner must be an int")
        agent.finish_episode(winner)

        saved = episode in milestone_set or episode == cfg.episode_cap
        if saved:
            save(build_checkpoint_path(cfg.checkpoint_dir, episode), episode)
        if saved or episode % LOG_EVERY == 0:
            line = f"episode={episode} winner={winner} {describe(result)}".rstrip()
            print(line + (" saved" if saved else ""), flush=True)

        if after_episode is not None:
            after_episode(episode)


def random_player(rng: np.random.Generator) -> Agent:
    """Return an agent that plays a uniformly random legal move."""

    def play(board: list[int], player: int) -> Move:
        moves = legal_moves(board, player)
        return moves[int(rng.integers(len(moves)))]

    return play


def evaluate_vs_random(
    agent: Agent,
    games: int,
    rng: np.random.Generator,
    max_plies: int,
) -> tuple[int, int, int]:
    """Play ``agent`` against a random mover, alternating colors.

    agent: the agent under test. Use a frozen agent so evaluation does not learn.
    games: number of games; the agent is Black in the even-numbered ones.
    rng: generator for the random opponent.
    max_plies: ply cap per game; a capped game counts as a draw.
    Returns ``(wins, draws, losses)`` from the agent's point of view.
    """
    opponent = random_player(rng)
    wins = draws = losses = 0
    for game in range(games):
        agent_is_black = game % 2 == 0
        black, white = (agent, opponent) if agent_is_black else (opponent, agent)
        winner = play_game(black, white, opening=None, max_plies=max_plies)["winner"]
        if winner == 0:
            draws += 1
        elif (winner == 1) == agent_is_black:
            wins += 1
        else:
            losses += 1
    return wins, draws, losses
