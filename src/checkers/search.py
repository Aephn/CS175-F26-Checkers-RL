"""Deterministic depth-limited alpha-beta search."""

from __future__ import annotations

import math
from numbers import Real
from collections.abc import Callable

from checkers.board import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    WHITE_KING,
    WHITE_MAN,
    _validate_board,
    _validate_player,
)
from checkers.moves import Move, apply_move, captured_squares, legal_moves

Evaluator = Callable[[list[int]], Real]


def material_evaluate(board: list[int]) -> float:
    """Return Black-relative material, counting a king as two men."""
    _validate_board(board)
    weights = {
        BLACK_MAN: 1.0,
        BLACK_KING: 2.0,
        WHITE_MAN: -1.0,
        WHITE_KING: -2.0,
        0: 0.0,
    }
    return sum(weights[piece] for piece in board)


def order_moves(moves: list[Move]) -> list[Move]:
    """Return a stable capture-first copy of a move list."""
    if not isinstance(moves, list):
        raise ValueError("moves must be a list")
    captures: list[Move] = []
    quiet: list[Move] = []
    for move in moves:
        (captures if captured_squares(move) else quiet).append(move)
    return captures + quiet


def _evaluate(evaluate: Evaluator, board: list[int]) -> float:
    value = evaluate(board)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("evaluate must return a real number")
    numeric = float(value)
    if math.isnan(numeric):
        raise ValueError("evaluate must not return NaN")
    return numeric


def alpha_beta(
    board: list[int], player: int, depth: int, evaluate: Evaluator
) -> Move:
    """Return the best move using Black-maximizing alpha-beta search."""
    _validate_board(board)
    _validate_player(player)
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    if not callable(evaluate):
        raise ValueError("evaluate must be callable")

    root_moves = order_moves(legal_moves(board, player))
    if not root_moves:
        raise ValueError("cannot search a position with no legal moves")

    def value(
        position: list[int], side: int, remaining: int, alpha: float, beta: float
    ) -> float:
        moves = order_moves(legal_moves(position, side))
        if not moves:
            return -math.inf if side == BLACK else math.inf
        if remaining == 0:
            return _evaluate(evaluate, position)

        if side == BLACK:
            best = -math.inf
            for move in moves:
                child = apply_move(position, move, side)
                best = max(best, value(child, -side, remaining - 1, alpha, beta))
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best

        best = math.inf
        for move in moves:
            child = apply_move(position, move, side)
            best = min(best, value(child, -side, remaining - 1, alpha, beta))
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    best_move = root_moves[0]
    best_score = -math.inf if player == BLACK else math.inf
    alpha, beta = -math.inf, math.inf

    for move in root_moves:
        child = apply_move(board, move, player)
        score = value(child, -player, depth - 1, alpha, beta)
        if (player == BLACK and score > best_score) or (
            player != BLACK and score < best_score
        ):
            best_move, best_score = move, score
        if player == BLACK:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move

