"""Train a TD(lambda) agent by playing against the Raven Checkers engine.

Unlike self-play, only the TD agent learns; Raven is a fixed opponent. The
agent plays Black in odd episodes and White in even ones. Because the value
function is on a Black-positive scale, one set of weights serves both colors.

Run from the repository root:

    git submodule update --init --recursive      # Raven checkout
    export PYTHONPATH="$(pwd):$(pwd)/rl:${PYTHONPATH}"
    python examples/train_td_vs_raven.py                       # warm start from episode_10000
    python examples/train_td_vs_raven.py --from-scratch        # no transfer
    python examples/train_td_vs_raven.py --raven-depth 2 --episodes 2000

Design notes
* The TD agent is only called on its own plies, so its TD updates bridge two
  plies (its state -> its next state) with Raven's reply folded into the
  environment. This is valid TD learning; the terminal reward still comes
  from the game result.
* Raven is deterministic-ish, so epsilon-random moves and a random 3-ply
  opening (``--random-opening``, on by default) keep the games from repeating.
* Checkpoints go to ``--out`` and use the same ``episode_N`` layout, so the
  existing eval scripts work on them. Episode numbers continue from
  ``--start-episode`` so curves line up with the source run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from checkers.board import BLACK, WHITE, initial_board
from checkers.game import play_game
from checkers.moves import apply_move, legal_moves
from checkers.raven import RavenAgent
from rl_agents.shared.checkpoints import build_checkpoint_path
from rl_agents.td.agent import TDAgent
from rl_agents.td.model import LinearValueFunction, load_checkpoint, save_checkpoint

LOG_EVERY = 100


def random_opening(rng: np.random.Generator) -> list:
    """Three random legal plies: Black, White, Black."""
    board = initial_board()
    opening = []
    for player in (BLACK, WHITE, BLACK):
        moves = legal_moves(board, player)
        move = moves[int(rng.integers(len(moves)))]
        board = apply_move(board, move, player)
        opening.append(move)
    return opening


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--init", type=Path,
                   default=Path("checkpoints/td_lambda_ab_4_v1/episode_10000"),
                   help="checkpoint to warm start from")
    p.add_argument("--from-scratch", action="store_true", help="ignore --init")
    p.add_argument("--start-episode", type=int, default=None,
                   help="episode counter offset (default: episode in --init meta, else 0)")
    p.add_argument("--episodes", type=int, default=5000, help="games to play in this run")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--out", type=Path, default=Path("checkpoints/td_lambda_vs_raven"))
    p.add_argument("--depth", type=int, default=4, help="TD agent alpha-beta depth")
    p.add_argument("--raven-depth", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--lambda", dest="lambda_", type=float, default=0.7)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raven-frac", type=float, default=0.5,
                   help="fraction of games vs Raven; the rest are self-play (1.0 = Raven only)")
    p.add_argument("--no-random-opening", dest="random_opening", action="store_false")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    start = 0
    if args.from_scratch:
        value_func = LinearValueFunction.random(rng, scale=0.01)
    else:
        value_func, meta = load_checkpoint(args.init)
        start = int(meta["episode"])
        print(f"warm start from {args.init} (episode {start})", flush=True)
    if args.start_episode is not None:
        start = args.start_episode

    agent = TDAgent(
        value_func,
        depth=args.depth,
        learning=True,
        alpha=args.alpha,
        lambda_=args.lambda_,
        gamma=args.gamma,
        epsilon=args.epsilon,
        rng=rng,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    wins = draws = losses = 0  # since last log line, from the TD agent's view
    with RavenAgent(depth=args.raven_depth, seed=args.seed) as raven:
        for i in range(1, args.episodes + 1):
            episode = start + i
            agent_is_black = i % 2 == 1
            vs_raven = rng.random() < args.raven_frac
            if vs_raven:
                black, white = (agent, raven) if agent_is_black else (raven, agent)
            else:  # self-play: the live agent plays both seats
                black = white = agent
            opening = random_opening(rng) if args.random_opening else None

            agent.reset_episode_state()
            try:
                result = play_game(
                    black, white, opening=opening, max_plies=args.max_plies
                )
            except Exception:
                agent.reset_episode_state()
                raise
            winner = result["winner"]
            agent.finish_episode(winner)

            if vs_raven:  # only Raven games count toward W/D/L
                if winner == 0:
                    draws += 1
                elif (winner == BLACK) == agent_is_black:
                    wins += 1
                else:
                    losses += 1

            saved = i % args.save_every == 0 or i == args.episodes
            if saved:
                save_checkpoint(
                    build_checkpoint_path(args.out, episode),
                    value_func=value_func,
                    episode=episode,
                    depth=args.depth,
                    alpha=args.alpha,
                    lambda_=args.lambda_,
                    gamma=args.gamma,
                    seed=args.seed,
                )
            if saved or i % LOG_EVERY == 0:
                norm = float(np.linalg.norm(value_func.w))
                print(
                    f"episode={episode} vs raven ({wins + draws + losses} games): "
                    f"W={wins} D={draws} L={losses} ||w||={norm:.4f}"
                    + (" saved" if saved else ""),
                    flush=True,
                )
                wins = draws = losses = 0

    print(f"done. checkpoints under: {args.out}")


if __name__ == "__main__":
    main()
