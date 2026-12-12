#!/usr/bin/env python3
"""Evaluate the built-in alpha-beta baseline against Raven Checkers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checkers.evaluation import paired_opening_gauntlet
from checkers.openings import OPENINGS
from checkers.raven import RavenAgent, RavenUnavailableError
from checkers.search import alpha_beta, material_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a paired-opening gauntlet against Raven Checkers."
    )
    parser.add_argument("--raven-path", type=Path)
    parser.add_argument("--raven-depth", type=int, default=4)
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
    if args.raven_depth < 1 or args.candidate_depth < 1:
        parser.error("search depths must be at least 1")

    def candidate_factory(_game_index):
        return lambda board, player: alpha_beta(
            board, player, args.candidate_depth, material_evaluate
        )

    def opponent_factory(game_index):
        return RavenAgent(
            args.raven_path,
            depth=args.raven_depth,
            seed=args.seed + game_index,
        )

    try:
        summary = paired_opening_gauntlet(
            candidate_factory,
            opponent_factory,
            OPENINGS[: args.openings],
            max_plies=args.max_plies,
        )
    except RavenUnavailableError as error:
        raise SystemExit(str(error)) from error

    print(
        f"Candidate vs Raven depth {args.raven_depth}: "
        f"{summary['wins']}W {summary['draws']}D {summary['losses']}L, "
        f"score {summary['score_percentage']:.1f}% over {summary['games']} games"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Summary: {args.json.resolve()}")


if __name__ == "__main__":
    main()

