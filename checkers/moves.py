"""Legal move generation and immutable move application."""

from __future__ import annotations

from checkers.board import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    WHITE,
    WHITE_KING,
    WHITE_MAN,
    _validate_board,
    _validate_player,
    rc_to_square,
    square_to_rc,
)

Move = tuple[int, ...]

_KING_DIRECTIONS = ((1, -1), (1, 1), (-1, -1), (-1, 1))


def _directions(piece: int) -> tuple[tuple[int, int], ...]:
    if piece in (BLACK_KING, WHITE_KING):
        return _KING_DIRECTIONS
    return ((1, -1), (1, 1)) if piece == BLACK_MAN else ((-1, -1), (-1, 1))


def _is_king(piece: int) -> bool:
    return abs(piece) == 2


def _promotion_row(piece: int, row: int) -> bool:
    return (piece == BLACK_MAN and row == 7) or (piece == WHITE_MAN and row == 0)


def _square_if_playable(row: int, col: int) -> int | None:
    if not (0 <= row < 8 and 0 <= col < 8):
        return None
    return rc_to_square(row, col)


def _capture_paths(board: list[int], start: int) -> list[Move]:
    paths: list[Move] = []

    def visit(position: int, current: list[int], path: Move) -> None:
        piece = current[position]
        row, col = square_to_rc(position)
        extended = False

        for dr, dc in _directions(piece):
            middle = _square_if_playable(row + dr, col + dc)
            landing = _square_if_playable(row + 2 * dr, col + 2 * dc)
            if middle is None or landing is None:
                continue
            if current[middle] * piece >= 0 or current[landing] != 0:
                continue

            extended = True
            next_board = current.copy()
            next_board[position] = 0
            next_board[middle] = 0
            next_piece = piece
            landing_row, _ = square_to_rc(landing)
            promoted = not _is_king(piece) and _promotion_row(piece, landing_row)
            if promoted:
                next_piece = BLACK_KING if piece == BLACK_MAN else WHITE_KING
            next_board[landing] = next_piece
            next_path = path + (landing,)

            if promoted:
                paths.append(next_path)
            else:
                visit(landing, next_board, next_path)

        if not extended and len(path) > 1:
            paths.append(path)

    visit(start, board, (start,))
    return paths


def legal_moves(board: list[int], player: int) -> list[Move]:
    """Return all legal moves, enforcing mandatory complete captures."""
    _validate_board(board)
    _validate_player(player)

    starts = [sq for sq, piece in enumerate(board) if piece * player > 0]
    captures = [move for sq in starts for move in _capture_paths(board, sq)]
    if captures:
        return sorted(captures)

    quiet: list[Move] = []
    for start in starts:
        piece = board[start]
        row, col = square_to_rc(start)
        for dr, dc in _directions(piece):
            landing = _square_if_playable(row + dr, col + dc)
            if landing is not None and board[landing] == 0:
                quiet.append((start, landing))
    return sorted(quiet)


def _validate_move_shape(move: Move) -> None:
    if not isinstance(move, tuple) or len(move) < 2:
        raise ValueError("move must be a tuple containing at least two squares")
    for square in move:
        square_to_rc(square)


def captured_squares(move: Move) -> list[int]:
    """Return captured-square indices derived from a complete move path."""
    _validate_move_shape(move)
    captured: list[int] = []
    step_sizes: list[int] = []

    for start, landing in zip(move, move[1:]):
        start_row, start_col = square_to_rc(start)
        end_row, end_col = square_to_rc(landing)
        row_delta = abs(end_row - start_row)
        col_delta = abs(end_col - start_col)
        if row_delta != col_delta or row_delta not in (1, 2):
            raise ValueError("move path contains a non-diagonal step")
        step_sizes.append(row_delta)
        if row_delta == 2:
            middle = rc_to_square(
                (start_row + end_row) // 2, (start_col + end_col) // 2
            )
            if middle is None:  # Defensive: diagonal jumps always cross a dark square.
                raise ValueError("move path contains an invalid jump")
            captured.append(middle)

    if len(move) > 2 and any(size != 2 for size in step_sizes):
        raise ValueError("multi-step paths must contain captures only")
    if len(set(step_sizes)) > 1:
        raise ValueError("move path cannot mix quiet steps and captures")
    return captured


def apply_move(board: list[int], move: Move, player: int) -> list[int]:
    """Validate and apply a legal move, returning an independent board."""
    _validate_board(board)
    _validate_player(player)
    _validate_move_shape(move)
    if move not in legal_moves(board, player):
        raise ValueError("move is not legal in the current position")

    result = board.copy()
    piece = result[move[0]]
    result[move[0]] = 0
    for start, landing in zip(move, move[1:]):
        start_row, start_col = square_to_rc(start)
        end_row, end_col = square_to_rc(landing)
        if abs(end_row - start_row) == 2:
            middle = rc_to_square(
                (start_row + end_row) // 2, (start_col + end_col) // 2
            )
            if middle is None:  # Already guaranteed by legal move validation.
                raise ValueError("move contains an invalid jump")
            result[middle] = 0
        result[landing] = piece
        if start != move[0]:
            result[start] = 0

    final_row, _ = square_to_rc(move[-1])
    if _promotion_row(piece, final_row):
        result[move[-1]] = BLACK_KING if player == BLACK else WHITE_KING
    return result

