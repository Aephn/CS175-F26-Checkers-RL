import unittest

from checkers.board import BLACK, BLACK_KING, WHITE, rc_to_square
from checkers.search import alpha_beta, material_evaluate, order_moves


def sq(row, col):
    square = rc_to_square(row, col)
    if square is None:
        raise AssertionError("test coordinate must be a dark square")
    return square


class SearchTests(unittest.TestCase):
    def test_order_moves_is_capture_first_and_stable(self):
        quiet_one = (sq(2, 1), sq(3, 0))
        capture = (sq(2, 3), sq(4, 5))
        quiet_two = (sq(2, 5), sq(3, 4))
        moves = [quiet_one, capture, quiet_two]
        self.assertEqual(order_moves(moves), [capture, quiet_one, quiet_two])
        self.assertEqual(moves, [quiet_one, capture, quiet_two])

    def test_material_evaluator_is_black_relative(self):
        board = [0] * 32
        board[0] = 1
        board[1] = BLACK_KING
        board[2] = -1
        self.assertEqual(material_evaluate(board), 2.0)

    def test_search_selects_double_capture(self):
        board = [0] * 32
        board[sq(2, 3)] = BLACK_KING
        board[sq(3, 2)] = -1
        board[sq(3, 4)] = -1
        board[sq(5, 6)] = -1
        expected = (sq(2, 3), sq(4, 5), sq(6, 7))
        self.assertEqual(alpha_beta(board, BLACK, 1, material_evaluate), expected)

    def test_search_is_deterministic(self):
        board = [0] * 32
        board[sq(2, 3)] = BLACK_KING
        board[sq(5, 4)] = -2
        results = [alpha_beta(board, BLACK, 3, material_evaluate) for _ in range(3)]
        self.assertEqual(results, [results[0]] * 3)

    def test_white_minimizes_black_relative_value(self):
        board = [0] * 32
        board[sq(1, 0)] = BLACK_KING
        board[sq(5, 2)] = -2
        move = alpha_beta(board, WHITE, 1, lambda state: state.index(-2))
        self.assertEqual(move, (sq(5, 2), sq(4, 1)))

    def test_search_rejects_invalid_root(self):
        with self.assertRaises(ValueError):
            alpha_beta([0] * 32, BLACK, 1, material_evaluate)
        with self.assertRaises(ValueError):
            alpha_beta([0] * 32, WHITE, 0, material_evaluate)

    def test_evaluator_must_return_number(self):
        board = [0] * 32
        board[sq(2, 1)] = 1
        board[sq(5, 2)] = -1
        with self.assertRaises(ValueError):
            alpha_beta(board, BLACK, 1, lambda _board: "bad")


if __name__ == "__main__":
    unittest.main()

