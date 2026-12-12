import unittest

from checkers.board import BLACK, BLACK_KING, WHITE, WHITE_KING, rc_to_square
from checkers.rules import is_draw, is_terminal, winner


def sq(row, col):
    square = rc_to_square(row, col)
    if square is None:
        raise AssertionError("test coordinate must be a dark square")
    return square


def distinct_history(length, piece_count=2):
    history = []
    for first in range(32):
        for second in range(32):
            if first == second:
                continue
            board = [0] * 32
            board[first] = BLACK_KING
            board[second] = WHITE_KING
            if piece_count == 3:
                third = next(s for s in range(32) if s not in (first, second))
                board[third] = 1
            history.append(board)
            if len(history) == length:
                return history
    raise AssertionError("not enough generated positions")


class RuleTests(unittest.TestCase):
    def test_win_by_elimination(self):
        board = [0] * 32
        board[sq(2, 1)] = 1
        self.assertEqual(winner(board, WHITE, [board]), BLACK)
        self.assertTrue(is_terminal(board, WHITE, [board]))

    def test_win_by_blocking(self):
        board = [0] * 32
        board[sq(0, 1)] = -1
        board[sq(5, 0)] = 1
        self.assertEqual(winner(board, WHITE, [board]), BLACK)

    def test_threefold_counts_only_same_player_to_move(self):
        current = [0] * 32
        current[sq(2, 1)] = BLACK_KING
        current[sq(5, 6)] = WHITE_KING
        other = current.copy()
        other[sq(2, 1)] = 0
        other[sq(3, 2)] = BLACK_KING

        self.assertTrue(is_draw(current, [current, other, current, other, current]))
        self.assertFalse(is_draw(current, [current, current, current]))

    def test_eighty_quiet_plies_is_draw(self):
        history = distinct_history(81)
        self.assertTrue(is_draw(history[-1], history))

    def test_capture_resets_quiet_clock(self):
        history = distinct_history(80, piece_count=3)
        after_capture = history[-1].copy()
        after_capture[next(i for i, piece in enumerate(after_capture) if piece == 1)] = 0
        history.append(after_capture)
        self.assertFalse(is_draw(after_capture, history))

    def test_two_hundred_ply_cap(self):
        history = distinct_history(201)
        self.assertTrue(is_draw(history[-1], history))

    def test_decisive_result_precedes_draw_threshold(self):
        board = [0] * 32
        board[sq(0, 1)] = -1
        board[sq(5, 0)] = 1
        history = [board.copy() for _ in range(201)]
        self.assertEqual(winner(board, WHITE, history), BLACK)

    def test_history_must_end_at_current_board(self):
        board = [0] * 32
        other = board.copy()
        other[0] = 1
        with self.assertRaises(ValueError):
            is_draw(board, [other])


if __name__ == "__main__":
    unittest.main()

