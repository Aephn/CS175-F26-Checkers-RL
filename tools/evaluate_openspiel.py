#!/usr/bin/env python3
"""Evaluate the built-in alpha-beta baseline against OpenSpiel opponents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checkers.evaluation import paired_opening_gauntlet
from checkers.openings import OPENINGS
from checkers.openspiel import OpenSpielAgent, OpenSpielUnavailableError
from checkers.search import alpha_beta, material_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a paired-opening gauntlet against OpenSpiel."
    )
    parser.add_argument("--bot", choices=("random", "mcts"), default="mcts")
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--uct-c", type=float, default=1.4142135623730951)
    parser.add_argument("--candidate-depth", type=int, default=4)
    parser.add_argument(
        "--openings", type=int, default=156, help="ranked openings to use (1-156)"
    )
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="optional summary output path")
    args = parser.parse_args()

    if not 1 <= args.openings <= len(OPENINGS):
        parser.error(f"--openings must be from 1 to {len(OPENINGS)}")
    if args.candidate_depth < 1:
        parser.error("--candidate-depth must be at least 1")

    def candidate_factory(_game_index):
        return lambda board, player: alpha_beta(
            board, player, args.candidate_depth, material_evaluate
        )

    def opponent_factory(game_index):
        return OpenSpielAgent(
            args.bot,
            seed=args.seed + game_index,
            simulations=args.simulations,
            rollouts=args.rollouts,
            uct_c=args.uct_c,
        )

    try:
        summary = paired_opening_gauntlet(
            candidate_factory,
            opponent_factory,
            OPENINGS[: args.openings],
            max_plies=args.max_plies,
        )
    except OpenSpielUnavailableError as error:
        raise SystemExit(str(error)) from error

    print(
        f"Candidate vs OpenSpiel {args.bot}: "
        f"{summary['wins']}W {summary['draws']}D {summary['losses']}L, "
        f"score {summary['score_percentage']:.1f}% over {summary['games']} games"
    )
    if summary["adjudicated_draws"]:
        print(
            f"OpenSpiel 40-ply draw boundary: {summary['adjudicated_draws']} games"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Summary: {args.json.resolve()}")


if __name__ == "__main__":
    main()

