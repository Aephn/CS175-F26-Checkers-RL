"""Terminal-state and history-based draw rules."""

from __future__ import annotations

from checkers.board import _validate_board, _validate_player
from checkers.moves import legal_moves

NO_CAPTURE_DRAW_PLIES = 80
MAX_GAME_PLIES = 200


def _validate_history(board: list[int], history: list[list[int]]) -> None:
    if not isinstance(history, list) or not history:
        raise ValueError("history must be a non-empty list of board snapshots")
    for snapshot in history:
        _validate_board(snapshot)
    if history[-1] != board:
        raise ValueError("history must end with the current board")


def _occupied(board: list[int]) -> int:
    return sum(piece != 0 for piece in board)


def is_draw(board: list[int], history: list[list[int]]) -> bool:
    """Return whether the current history meets a project draw rule."""
    _validate_board(board)
    _validate_history(board, history)

    total_plies = len(history) - 1
    if total_plies >= MAX_GAME_PLIES:
        return True

    current = tuple(board)
    current_index = len(history) - 1
    repetitions = sum(
        tuple(snapshot) == current and (current_index - index) % 2 == 0
        for index, snapshot in enumerate(history)
    )
    if repetitions >= 3:
        return True

    quiet_plies = 0
    for before, after in zip(reversed(history[:-1]), reversed(history[1:])):
        if _occupied(after) < _occupied(before):
            break
        quiet_plies += 1
        if quiet_plies >= NO_CAPTURE_DRAW_PLIES:
            return True
    return False


def winner(board: list[int], player: int, history: list[list[int]]) -> int | None:
    """Return the game result from the position of the side to move."""
    _validate_board(board)
    _validate_player(player)
    _validate_history(board, history)

    if not any(piece * player > 0 for piece in board):
        return -player
    if not any(piece * -player > 0 for piece in board):
        return player
    if not legal_moves(board, player):
        return -player
    if is_draw(board, history):
        return 0
    return None


def is_terminal(board: list[int], player: int, history: list[list[int]]) -> bool:
    """Return whether a win or draw has ended the game."""
    return winner(board, player, history) is not None

