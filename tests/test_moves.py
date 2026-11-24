import unittest

from checkers.board import BLACK, BLACK_KING, WHITE, initial_board, rc_to_square
from checkers.moves import apply_move, captured_squares, legal_moves


def sq(row, col):
    square = rc_to_square(row, col)
    if square is None:
        raise AssertionError("test coordinate must be a dark square")
    return square


class MoveTests(unittest.TestCase):
    def test_initial_black_has_seven_moves(self):
        moves = legal_moves(initial_board(), BLACK)
        self.assertEqual(len(moves), 7)
        self.assertEqual(moves, sorted(moves))

    def test_white_moves_toward_decreasing_rows(self):
        board = [0] * 32
        board[sq(5, 2)] = -1
        self.assertEqual(
            legal_moves(board, WHITE),
            [(sq(5, 2), sq(4, 1)), (sq(5, 2), sq(4, 3))],
        )

    def test_capture_is_mandatory_across_board(self):
        board = [0] * 32
        board[sq(2, 1)] = 1
        board[sq(3, 2)] = -1
        board[sq(2, 5)] = 1
        self.assertEqual(legal_moves(board, BLACK), [(sq(2, 1), sq(4, 3))])

    def test_double_jump_is_one_move(self):
        board = [0] * 32
        board[sq(2, 1)] = 1
        board[sq(3, 2)] = -1
        board[sq(5, 4)] = -1
        move = (sq(2, 1), sq(4, 3), sq(6, 5))

        self.assertEqual(legal_moves(board, BLACK), [move])
        self.assertEqual(captured_squares(move), [sq(3, 2), sq(5, 4)])

        updated = apply_move(board, move, BLACK)
        self.assertEqual(updated[sq(6, 5)], 1)
        self.assertEqual(updated.count(-1), 0)
        self.assertEqual(board[sq(2, 1)], 1)
        self.assertEqual(board.count(-1), 2)

    def test_promotion_ends_capture_sequence(self):
        board = [0] * 32
        board[sq(5, 0)] = 1
        board[sq(6, 1)] = -1
        board[sq(6, 3)] = -1
        move = (sq(5, 0), sq(7, 2))

        self.assertEqual(legal_moves(board, BLACK), [move])
        updated = apply_move(board, move, BLACK)
        self.assertEqual(updated[sq(7, 2)], BLACK_KING)
        self.assertEqual(updated[sq(6, 3)], -1)

    def test_king_can_move_and_capture_backward(self):
        board = [0] * 32
        board[sq(4, 3)] = BLACK_KING
        board[sq(3, 2)] = -1
        self.assertEqual(legal_moves(board, BLACK), [(sq(4, 3), sq(2, 1))])

    def test_partial_multi_jump_is_illegal(self):
        board = [0] * 32
        board[sq(2, 1)] = 1
        board[sq(3, 2)] = -1
        board[sq(5, 4)] = -1
        with self.assertRaises(ValueError):
            apply_move(board, (sq(2, 1), sq(4, 3)), BLACK)

    def test_quiet_move_has_no_captured_squares(self):
        self.assertEqual(captured_squares((sq(2, 1), sq(3, 2))), [])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            legal_moves([0] * 31, BLACK)
        with self.assertRaises(ValueError):
            legal_moves([0] * 32, 0)
        with self.assertRaises(ValueError):
            captured_squares((sq(2, 1), sq(2, 3)))


if __name__ == "__main__":
    unittest.main()

