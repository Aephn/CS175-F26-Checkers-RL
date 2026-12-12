#!/usr/bin/env python3
"""Play checkers in the terminal or generate a headless HTML demo replay."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checkers.board import BLACK, format_board
from checkers.game import Agent, play_game
from checkers.moves import legal_moves
from checkers.openings import OPENINGS, random_opening
from checkers.search import alpha_beta, material_evaluate
from checkers.visualize import write_board_svg, write_replay_html


def _human_agent(board: list[int], player: int):
    moves = legal_moves(board, player)
    print("\n" + format_board(board))
    print(f"\n{'Black' if player == BLACK else 'White'} to move")
    for index, move in enumerate(moves, start=1):
        print(f"  {index:>2}. {'-'.join(str(square + 1) for square in move)}")
    while True:
        try:
            choice = int(input("Choose move number: "))
        except ValueError:
            print(f"Enter a number from 1 to {len(moves)}.")
            continue
        if 1 <= choice <= len(moves):
            return moves[choice - 1]
        print(f"Enter a number from 1 to {len(moves)}.")


def _agent(name: str, rng: random.Random, depth: int) -> Agent:
    if name == "human":
        return _human_agent
    if name == "first":
        return lambda board, player: legal_moves(board, player)[0]
    if name == "random":
        return lambda board, player: rng.choice(legal_moves(board, player))
    return lambda board, player: alpha_beta(board, player, depth, material_evaluate)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Terminal play and headless recording for the checkers engine."
    )
    parser.add_argument("--black", choices=("human", "search", "random", "first"), default="search")
    parser.add_argument("--white", choices=("human", "search", "random", "first"), default="search")
    parser.add_argument("--depth", type=int, default=2, help="alpha-beta depth")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opening", default="none", help="none, random, or deck index 1-156")
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--record", type=Path, help="write a self-contained HTML replay")
    parser.add_argument("--snapshot", type=Path, help="write the final board as SVG")
    args = parser.parse_args()

    if args.depth < 1:
        parser.error("--depth must be at least 1")
    rng = random.Random(args.seed)
    if args.opening == "none":
        opening = None
    elif args.opening == "random":
        opening = random_opening(rng)
    else:
        try:
            opening = list(OPENINGS[int(args.opening) - 1])
        except (ValueError, IndexError):
            parser.error("--opening must be none, random, or a deck index from 1 to 156")

    result = play_game(
        _agent(args.black, rng, args.depth),
        _agent(args.white, rng, args.depth),
        opening=opening,
        max_plies=args.max_plies,
    )
    labels = {1: "Black", -1: "White", 0: "Draw"}
    print(f"Result: {labels[result['winner']]} after {result['plies']} plies")

    if args.record:
        path = write_replay_html(result, args.record, title="CS175 Checkers Demo")
        print(f"Replay: {path.resolve()}")
    if args.snapshot:
        last_move = result["moves"][-1] if result["moves"] else None
        path = write_board_svg(result["boards"][-1], args.snapshot, last_move)
        print(f"Snapshot: {path.resolve()}")


if __name__ == "__main__":
    main()

