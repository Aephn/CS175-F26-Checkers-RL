"""Gather evaluation data for a directory of checkpoints.

For every ``episode_<n>`` checkpoint folder, each benchmark suite plays
``GAMES_PER_SUITE`` games (half as Black, half as White) and records, from the
checkpoint's point of view:

* win / draw / loss counts and rates (plus WR + draw/2 score)
* game length (plies): avg / min / max
* remaining pieces at game end: avg / min / max for the checkpoint, the
  opponent, and the board total
* the same win/draw/loss split by color so first-move advantage is visible

Suites: ``self_play``, ``other_model`` (DQN or TD at the same episode count),
``random``, and ``engines`` (alpha-beta, OpenSpiel MCTS, Raven Checkers, plus any
extra engines passed in).

Run with the repo root and ``rl`` on ``PYTHONPATH`` (see examples/train_dqn.py).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from collections.abc import Callable

import numpy as np

from checkers.board import initial_board
from checkers.evaluation import AdjudicatedDraw
from checkers.game import play_game
from checkers.openings import OPENINGS, apply_opening
from checkers.search import alpha_beta, material_evaluate
from rl_agents.agent import Agent
from rl_agents.shared.self_play import random_player

GAMES_PER_SUITE = 200  # 100 as Black + 100 as White
MAX_PLIES = 200
OPENING_SEED = 0
_EPISODE_RE = re.compile(r"^episode_(\d+)$")

# A factory builds a fresh opponent for each game (some engines keep state).
AgentFactory = Callable[[int], Agent]


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def list_checkpoints(dir_path: Path | str) -> list[tuple[int, Path]]:
    """Return ``(episode, folder)`` for each checkpoint folder, sorted by episode.

    dir_path: directory holding ``episode_<n>`` folders, as written by training.
    """
    found = []
    for child in Path(dir_path).iterdir():
        match = _EPISODE_RE.match(child.name)
        if child.is_dir() and match:
            found.append((int(match.group(1)), child))
    return sorted(found)


def load_agent(checkpoint: Path | str) -> Agent:
    """Load a frozen, greedy agent from a checkpoint folder.

    checkpoint: folder with ``weights.npy`` (TD) or ``model.pt`` (DQN) and
        ``meta.json``. The weights file decides which agent class is built.
    Raises ``FileNotFoundError`` if neither weights file is present.
    """
    checkpoint = Path(checkpoint)
    if (checkpoint / "weights.npy").is_file():
        from rl_agents.td.agent import TDAgent

        return TDAgent.from_checkpoint(checkpoint, learning=False)
    if (checkpoint / "model.pt").is_file():
        from rl_agents.dqn.agent import DQNAgent

        return DQNAgent.from_checkpoint(checkpoint)
    raise FileNotFoundError(f"no weights.npy or model.pt in {checkpoint}")


# ---------------------------------------------------------------------------
# Single-game and per-suite statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GameRecord:
    """One finished game, seen from the checkpoint under test (the candidate).

    outcome: ``1`` candidate win, ``0`` draw, ``-1`` candidate loss.
    candidate_is_black: True if the candidate played Black.
    plies: number of moves played.
    candidate_pieces: candidate pieces left on the final board.
    opponent_pieces: opponent pieces left on the final board.
    """

    outcome: int  # 1 win, 0 draw, -1 loss
    candidate_is_black: bool
    plies: int
    candidate_pieces: int
    opponent_pieces: int


def play_one(
    candidate: Agent,
    opponent: Agent,
    candidate_is_black: bool,
    max_plies: int = MAX_PLIES,
    opening: list[tuple[int, int]] | None = None,
) -> GameRecord:
    """Play one game and summarize it for the candidate.

    candidate: frozen agent under test.
    opponent: agent it plays against.
    candidate_is_black: True to seat the candidate as Black, else White.
    max_plies: ply cap per game; a capped game counts as a draw.
    opening: optional three-move opening played before the agents take over.
    """
    if opening is None:
        last = {"board": initial_board(), "plies": 0}
    else:
        last = {"board": apply_opening(initial_board(), opening), "plies": 3}

    def tracked(agent: Agent) -> Agent:
        def move(board, player):
            last["board"] = board
            chosen = agent(board, player)
            last["plies"] += 1
            return chosen

        return move

    black, white = (
        (candidate, opponent) if candidate_is_black else (opponent, candidate)
    )
    try:
        result = play_game(
            tracked(black), tracked(white), opening=opening, max_plies=max_plies
        )
    except AdjudicatedDraw:  # external engine hit its own draw rule
        result = {"winner": 0, "plies": last["plies"], "boards": [last["board"]]}
    winner = result["winner"]  # 1 Black, -1 White, 0 draw
    if winner == 0:
        outcome = 0
    else:
        outcome = 1 if (winner == 1) == candidate_is_black else -1

    final_board = result["boards"][-1]
    black_pieces = sum(1 for p in final_board if p > 0)
    white_pieces = sum(1 for p in final_board if p < 0)
    mine, theirs = (
        (black_pieces, white_pieces)
        if candidate_is_black
        else (white_pieces, black_pieces)
    )
    return GameRecord(outcome, candidate_is_black, int(result["plies"]), mine, theirs)


def _spread(values: list[int]) -> dict[str, float]:
    """Return ``{"avg", "min", "max"}`` of ``values``."""
    return {"avg": float(mean(values)), "min": min(values), "max": max(values)}


def _outcome_counts(records: list[GameRecord]) -> dict[str, float]:
    """Return win/draw/loss counts and rates, plus ``score`` (wins + draws / 2).

    records: games to count. An empty list gives all zeros.
    """
    n = len(records)
    wins = sum(r.outcome == 1 for r in records)
    draws = sum(r.outcome == 0 for r in records)
    losses = n - wins - draws
    if n == 0:
        return {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "win_rate": 0.0,
            "draw_rate": 0.0,
            "loss_rate": 0.0,
            "score": 0.0,
        }
    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n,
        "draw_rate": draws / n,
        "loss_rate": losses / n,
        "score": (wins + 0.5 * draws) / n,  # WR + half the draws
    }


def summarize(records: list[GameRecord]) -> dict[str, object]:
    """Aggregate games into the stats recorded for one suite.

    records: finished games, all from the same candidate and opponent.
    Returns outcome counts and rates, ``game_length`` and piece spreads, and
    the outcome split under ``as_black`` and ``as_white``.
    """
    if not records:
        raise ValueError("no games to summarize")
    return {
        **_outcome_counts(records),
        "game_length": _spread([r.plies for r in records]),
        "candidate_pieces": _spread([r.candidate_pieces for r in records]),
        "opponent_pieces": _spread([r.opponent_pieces for r in records]),
        "total_pieces": _spread(
            [r.candidate_pieces + r.opponent_pieces for r in records]
        ),
        "as_black": _outcome_counts([r for r in records if r.candidate_is_black]),
        "as_white": _outcome_counts([r for r in records if not r.candidate_is_black]),
    }


def run_match(
    candidate: Agent,
    opponent_factory: AgentFactory,
    games: int = GAMES_PER_SUITE,
    max_plies: int = MAX_PLIES,
    use_openings: bool = True,
) -> dict[str, object]:
    """Play ``games`` games, half as each color, against fresh opponents.

    With ``use_openings`` every game pair (one as Black, one as White) starts
    from the same 3-move opening; the openings are a fixed seeded sample of
    ``OPENINGS`` so every checkpoint sees the same ones.

    candidate: frozen agent under test.
    opponent_factory: ``factory(game_index) -> Agent``, called once per game.
    games: total games; must be even so colors split evenly.
    max_plies: ply cap per game; a capped game counts as a draw.
    Returns the ``summarize`` stats for the match.
    """
    if games < 2 or games % 2:
        raise ValueError("games must be an even number >= 2")
    pairs = games // 2
    if use_openings:
        order = random.Random(OPENING_SEED).sample(range(len(OPENINGS)), len(OPENINGS))
        openings = [list(OPENINGS[order[i % len(order)]]) for i in range(pairs)]
    records = []
    for game in range(games):
        candidate_is_black = game % 2 == 0
        opponent = opponent_factory(game)
        opening = openings[game // 2] if use_openings else None
        records.append(
            play_one(candidate, opponent, candidate_is_black, max_plies, opening)
        )
    return summarize(records)


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------


def eval_self_play(
    checkpoint: Path | str, games: int = GAMES_PER_SUITE, max_plies: int = MAX_PLIES
) -> dict[str, object]:
    """Play a checkpoint against a separate frozen copy of itself.

    checkpoint: folder of the checkpoint under test.
    games: total games, split evenly between colors.
    max_plies: ply cap per game.
    Both sides are identical, so ``as_black`` and ``as_white`` show the seat bias.
    """
    candidate = load_agent(checkpoint)
    return run_match(candidate, lambda _i: load_agent(checkpoint), games, max_plies)


def eval_vs_other_model(
    checkpoint: Path | str,
    other_checkpoint: Path | str,
    games: int = GAMES_PER_SUITE,
    max_plies: int = MAX_PLIES,
) -> dict[str, object]:
    """Play a checkpoint against a checkpoint of another model.

    checkpoint: folder of the checkpoint under test.
    other_checkpoint: folder of the opponent, such as DQN at the same episode.
    games: total games, split evenly between colors.
    max_plies: ply cap per game.
    """
    candidate = load_agent(checkpoint)
    other = load_agent(other_checkpoint)
    return run_match(candidate, lambda _i: other, games, max_plies)


def eval_vs_random(
    checkpoint: Path | str,
    games: int = GAMES_PER_SUITE,
    max_plies: int = MAX_PLIES,
    seed: int = 0,
) -> dict[str, object]:
    """Play a checkpoint against a uniformly random mover.

    checkpoint: folder of the checkpoint under test.
    games: total games, split evenly between colors.
    max_plies: ply cap per game.
    seed: seed for the random opponent.
    """
    candidate = load_agent(checkpoint)
    rng = np.random.default_rng(seed)
    return run_match(candidate, lambda _i: random_player(rng), games, max_plies)


def alpha_beta_factory(depth: int = 4) -> AgentFactory:
    """Return a factory for a material-evaluation alpha-beta engine.

    depth: search depth in plies.
    """
    engine = lambda board, player: alpha_beta(board, player, depth, material_evaluate)
    return lambda _i: engine


def mcts_factory(
    simulations: int = 500, rollouts: int = 1, seed: int = 0
) -> AgentFactory:
    """Return a factory for an OpenSpiel MCTS opponent.

    simulations: MCTS simulations per move.
    rollouts: random rollouts per leaf.
    seed: base seed; game ``i`` uses ``seed + i``.
    Needs ``pip install open_spiel``.
    """
    from checkers.openspiel import OpenSpielAgent

    return lambda i: OpenSpielAgent(
        "mcts", seed=seed + i, simulations=simulations, rollouts=rollouts
    )


def raven_factory(depth: int = 4, seed: int = 0) -> AgentFactory:
    """Return a factory for the Raven Checkers alpha-beta bot.

    depth: Raven search depth in plies.
    seed: seed for Raven's worker process.
    Raven keeps no state between moves, so one worker is shared by every game.
    Raises ``RavenUnavailableError`` if ``external/raven-checkers`` is missing.
    """
    from checkers.raven import RavenAgent

    agent = RavenAgent(depth=depth, seed=seed)
    return lambda _i: agent


def default_engines() -> dict[str, AgentFactory]:
    """Return the built-in engine factories keyed by name.

    Alpha-beta is always included. MCTS and Raven are skipped, with a printed
    message, when they are not installed.
    """
    engines: dict[str, AgentFactory] = {"alpha_beta_d4": alpha_beta_factory(4)}
    for name, build in (
        ("mcts_500", lambda: mcts_factory(500)),
        ("raven_d4", lambda: raven_factory(4)),
    ):
        try:
            engines[name] = build()
        except Exception as error:  # engine not installed / checkout missing
            print(f"skipping {name} engine: {error}")
    return engines


def eval_vs_engines(
    checkpoint: Path | str,
    engines: dict[str, AgentFactory] | None = None,
    games: int = GAMES_PER_SUITE,
    max_plies: int = MAX_PLIES,
) -> dict[str, dict[str, object]]:
    """Play a checkpoint against each named engine.

    checkpoint: folder of the checkpoint under test.
    engines: ``{name: factory}``. ``None`` uses ``default_engines()``.
    games: total games per engine, split evenly between colors.
    max_plies: ply cap per game.
    Returns ``{name: stats}``.
    """
    engines = default_engines() if engines is None else engines
    candidate = load_agent(checkpoint)
    return {
        name: run_match(candidate, factory, games, max_plies)
        for name, factory in engines.items()
    }


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------


def data_eval(
    checkpoint_dir: Path | str,
    *,
    other_model_dir: Path | str | None = None,
    engines: dict[str, AgentFactory] | None = None,
    suites: tuple[str, ...] = ("self_play", "other_model", "random", "engines"),
    games: int = GAMES_PER_SUITE,
    max_plies: int = MAX_PLIES,
    seed: int = 0,
    output_json: Path | str | None = None,
    verbose: bool = True,
) -> dict[int, dict[str, object]]:
    """Run every suite on every checkpoint in ``checkpoint_dir``.

    checkpoint_dir: folder of ``episode_<n>`` checkpoints for the model under test.
    other_model_dir: folder of another model's checkpoints (e.g. DQN). Its
        checkpoint with the same episode number is the opponent; episodes
        without a match are skipped for that suite.
    engines: engine factories for the ``engines`` suite. ``None`` uses
        ``default_engines()``.
    suites: which suites to run.
    games: games per suite; even, split evenly between colors.
    max_plies: ply cap per game.
    seed: base seed for the random opponent; each episode adds its number.
    output_json: optional path to write the results to.
    verbose: print one summary line per checkpoint.
    Returns ``{episode: {suite: stats}}``; ``engines`` maps to ``{name: stats}``.
    """
    other_by_episode = (
        dict(list_checkpoints(other_model_dir)) if other_model_dir is not None else {}
    )
    results: dict[int, dict[str, object]] = {}

    for episode, path in list_checkpoints(checkpoint_dir):
        per_ckpt: dict[str, object] = {}
        if "self_play" in suites:
            per_ckpt["self_play"] = eval_self_play(path, games, max_plies)
        if "other_model" in suites and episode in other_by_episode:
            per_ckpt["other_model"] = eval_vs_other_model(
                path, other_by_episode[episode], games, max_plies
            )
        if "random" in suites:
            per_ckpt["random"] = eval_vs_random(path, games, max_plies, seed + episode)
        if "engines" in suites:
            per_ckpt["engines"] = eval_vs_engines(path, engines, games, max_plies)
        results[episode] = per_ckpt

        if verbose:
            print(f"episode {episode}: " + _one_line(per_ckpt), flush=True)

    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _one_line(per_ckpt: dict[str, object]) -> str:
    """Format one checkpoint's suites as ``name=XW/YD`` progress text."""
    parts = []
    for suite, stats in per_ckpt.items():
        if suite == "engines":
            for name, s in stats.items():
                parts.append(f"{name}={s['win_rate']:.0%}W/{s['draw_rate']:.0%}D")
        else:
            parts.append(f"{suite}={stats['win_rate']:.0%}W/{stats['draw_rate']:.0%}D")
    return " ".join(parts)


def gather_data_from_dir(dir_path: Path, **kwargs) -> dict[int, dict[str, object]]:
    """Alias for ``data_eval`` on a directory of checkpoints.

    dir_path: directory of ``episode_<n>`` checkpoint folders.
    kwargs: passed through to ``data_eval``.
    """
    return data_eval(dir_path, **kwargs)
