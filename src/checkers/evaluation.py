"""Paired-opening evaluation helpers for candidate agents."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from checkers.game import Agent, play_game
from checkers.moves import Move

AgentFactory = Callable[[int], Agent]


class AdjudicatedDraw(RuntimeError):
    """Signal that an external opponent reached its own draw boundary."""


def paired_opening_gauntlet(
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    openings: Sequence[Sequence[Move]],
    *,
    max_plies: int = 200,
) -> dict[str, object]:
    """Play each opening twice with colors swapped and summarize the candidate."""
    if not callable(candidate_factory) or not callable(opponent_factory):
        raise ValueError("agent factories must be callable")
    if not isinstance(openings, Sequence) or not openings:
        raise ValueError("openings must be a non-empty sequence")
    if type(max_plies) is not int or max_plies < 3:
        raise ValueError("max_plies must be an integer of at least three")

    wins = draws = losses = adjudicated_draws = 0
    by_color = {
        "black": {"wins": 0, "draws": 0, "losses": 0},
        "white": {"wins": 0, "draws": 0, "losses": 0},
    }
    game_index = 0

    for opening in openings:
        opening_list = list(opening)
        for candidate_player in (1, -1):
            candidate = candidate_factory(game_index)
            opponent = opponent_factory(game_index)
            black = candidate if candidate_player == 1 else opponent
            white = candidate if candidate_player == -1 else opponent
            try:
                result = play_game(
                    black, white, opening=opening_list, max_plies=max_plies
                )
                winner = result["winner"]
            except AdjudicatedDraw:
                winner = 0
                adjudicated_draws += 1
            color = "black" if candidate_player == 1 else "white"
            if winner == candidate_player:
                wins += 1
                by_color[color]["wins"] += 1
            elif winner == 0:
                draws += 1
                by_color[color]["draws"] += 1
            else:
                losses += 1
                by_color[color]["losses"] += 1
            game_index += 1

    games = wins + draws + losses
    return {
        "games": games,
        "openings": len(openings),
        "wins": wins,
        "draws": draws,
        "adjudicated_draws": adjudicated_draws,
        "losses": losses,
        "score": wins + 0.5 * draws,
        "score_percentage": 100.0 * (wins + 0.5 * draws) / games,
        "by_color": by_color,
    }

