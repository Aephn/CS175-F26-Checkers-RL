"""Spectate a game between two frozen agent checkpoints (TD(lambda) or DQN).

Each side's architecture is auto-detected from the checkpoint folder
(``weights.npy`` -> TD, ``model.pt`` -> DQN). Override with ``--black-type`` /
``--white-type`` if needed.

Run from the repository root (venv active):

    export PYTHONPATH="$(pwd):${PYTHONPATH}"
    python examples/play_agent_vs_agent.py \\
        --black checkpoints/td_lambda_demo/episode_50 \\
        --white checkpoints/dqn_demo/episode_100
    python examples/play_agent_vs_agent.py --black ... --white ... --random-opening
    python examples/play_agent_vs_agent.py --black ... --white ... --delay 0.8
    python examples/play_agent_vs_agent.py --black ... --white ... --ascii
    python examples/play_agent_vs_agent.py --black ... --white ... \\
        --skip --record artifacts/game.gif

``--depth`` / ``--black-depth`` / ``--white-depth`` only affect TD agents; DQN
agents evaluate afterstates with one network pass and do no search.

``--skip`` plays the match headlessly (no live spectating), then — when
``--record`` is set — scrubs the finished game through the visual board just
long enough to capture frames and write the file.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from collections.abc import Callable

from checkers.board import format_board, initial_board
from checkers.game import play_game
from checkers.moves import Move
from checkers.openings import apply_opening, random_opening

_EXAMPLES_DIR = Path(__file__).resolve().parent
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

TD_WEIGHTS = "weights.npy"
DQN_WEIGHTS = "model.pt"

Agent = Callable[[list[int], int], Move]


def _label(path: Path) -> str:
    return path.name


def detect_kind(directory: Path) -> str:
    """Return ``"td"`` or ``"dqn"`` based on which weights file the folder has."""
    has_td = (directory / TD_WEIGHTS).is_file()
    has_dqn = (directory / DQN_WEIGHTS).is_file()
    if has_td and not has_dqn:
        return "td"
    if has_dqn and not has_td:
        return "dqn"
    if has_td and has_dqn:
        raise SystemExit(
            f"{directory} contains both {TD_WEIGHTS} and {DQN_WEIGHTS}; "
            "pass --black-type / --white-type explicitly"
        )
    raise SystemExit(
        f"{directory} has neither {TD_WEIGHTS} (TD) nor {DQN_WEIGHTS} (DQN); "
        "is this a complete checkpoint folder?"
    )


def load_agent(kind: str, directory: Path, depth: int | None) -> Agent:
    """Load a frozen (non-learning, greedy) agent of the given architecture."""
    if kind == "dqn":
        # Imported lazily so TD-only runs do not require PyTorch.
        from rl_agents.dqn import DQNAgent

        if depth is not None:
            print(f"Note: --depth ignored for DQN agent ({directory.name}).")
        return DQNAgent.from_checkpoint(directory)

    from rl_agents.td import TDAgent

    return TDAgent.from_checkpoint(directory, learning=False, depth=depth)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spectate agent checkpoint vs agent checkpoint (TD or DQN)"
    )
    parser.add_argument(
        "--black",
        type=Path,
        required=True,
        help="Checkpoint directory for Black",
    )
    parser.add_argument(
        "--white",
        type=Path,
        required=True,
        help="Checkpoint directory for White",
    )
    parser.add_argument(
        "--black-type",
        choices=("auto", "td", "dqn"),
        default="auto",
        help="Architecture of the Black checkpoint (default: auto-detect)",
    )
    parser.add_argument(
        "--white-type",
        choices=("auto", "td", "dqn"),
        default="auto",
        help="Architecture of the White checkpoint (default: auto-detect)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="Override search depth for both sides (TD agents only)",
    )
    parser.add_argument(
        "--black-depth",
        type=int,
        default=None,
        help="Override search depth for Black only (TD agents only)",
    )
    parser.add_argument(
        "--white-depth",
        type=int,
        default=None,
        help="Override search depth for White only (TD agents only)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to show each position before the side to move thinks (GUI only)",
    )
    parser.add_argument(
        "--random-opening",
        action="store_true",
        help="Start from a random official ACF 3-move opening (then White to move)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed used when --random-opening is set",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Print only the final result in the terminal (no GUI)",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Save a screen recording of the GUI (.gif or .mp4)",
    )
    parser.add_argument(
        "--record-frame-ms",
        type=int,
        default=500,
        help="Default milliseconds per recorded frame (default: 500)",
    )
    parser.add_argument(
        "--skip",
        action="store_true",
        help=(
            "Play headlessly as fast as possible; with --record, scrub the "
            "finished game through the GUI only to capture frames, then exit"
        ),
    )
    args = parser.parse_args()
    if args.record is not None and args.ascii:
        raise SystemExit("--record requires the GUI (omit --ascii)")
    if args.skip and args.ascii:
        raise SystemExit("--skip and --ascii are redundant; use one")

    opening = None
    if args.random_opening:
        opening = random_opening(random.Random(args.seed))
        print(f"Opening moves: {opening}")

    black_depth = args.black_depth if args.black_depth is not None else args.depth
    white_depth = args.white_depth if args.white_depth is not None else args.depth

    black_kind = (
        detect_kind(args.black) if args.black_type == "auto" else args.black_type
    )
    white_kind = (
        detect_kind(args.white) if args.white_type == "auto" else args.white_type
    )
    black_name = f"{black_kind}:{_label(args.black)}"
    white_name = f"{white_kind}:{_label(args.white)}"

    black = load_agent(black_kind, args.black, black_depth)
    white = load_agent(white_kind, args.white, white_depth)

    def _print_result(result: dict[str, object]) -> None:
        print()
        print(format_board(result["boards"][-1]))
        winner = {1: "Black", -1: "White", 0: "Draw"}[int(result["winner"])]
        print(
            f"Result: {winner} after {result['plies']} plies "
            f"(Black={black_name}, White={white_name})"
        )

    if args.ascii:
        _print_result(play_game(black, white, opening=opening))
        return

    if args.skip:
        result = play_game(black, white, opening=opening)
        _print_result(result)
        if args.record is None:
            return

        from visual_board import VisualBoard

        ui = VisualBoard(
            title=f"Checkers — {black_name} (Black) vs {white_name} (White)",
            record_path=args.record,
            frame_ms=args.record_frame_ms,
        )
        boards = result["boards"]
        moves = result["moves"]
        ui.show_position(boards[0], "Initial position")
        for ply, (board, move) in enumerate(zip(boards[1:], moves), start=1):
            side = "Black" if (ply - 1) % 2 == 0 else "White"
            path = "-".join(str(square + 1) for square in move)
            ui.show_position(board, f"Ply {ply}: {side} {path}")
        detail = {
            1: f"Black ({black_name}) wins",
            -1: f"White ({white_name}) wins",
            0: "Draw",
        }[int(result["winner"])]
        ui.show_position(
            boards[-1],
            f"{detail} after {result['plies']} plies",
        )
        ui.pause(max(args.record_frame_ms, 1500))
        path = ui.save_recording()
        if path is not None:
            print(f"Recording: {path.resolve()}")
        ui.root.destroy()
        return

    from visual_board import VisualBoard

    ui = VisualBoard(
        title=f"Checkers — {black_name} (Black) vs {white_name} (White)",
        record_path=args.record,
        frame_ms=args.record_frame_ms,
    )
    delay_ms = max(0, int(round(args.delay * 1000)))

    if opening is not None:
        started = apply_opening(initial_board(), opening)
        ui.show_position(
            started,
            f"Random 3-move opening applied — White to move next ({opening})",
        )
        ui.pause(max(delay_ms, 1200))

    black_fn = ui.wrap_bot(black, name=black_name, delay_ms=delay_ms)
    white_fn = ui.wrap_bot(white, name=white_name, delay_ms=delay_ms)

    try:
        result = play_game(black_fn, white_fn, opening=opening)
    except RuntimeError as exc:
        print(exc)
        return

    detail = {
        1: f"Black ({black_name}) wins",
        -1: f"White ({white_name}) wins",
        0: "Draw",
    }[int(result["winner"])]
    ui.show_position(result["boards"][-1], detail)
    ui.show_result(
        int(result["winner"]),
        int(result["plies"]),
        message=f"{detail} after {result['plies']} plies",
    )

if __name__ == "__main__":
    main()
