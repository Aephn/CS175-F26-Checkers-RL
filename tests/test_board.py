import unittest

import numpy as np

from checkers.board import encode, format_board, initial_board, rc_to_square, square_to_rc


class BoardTests(unittest.TestCase):
    def test_square_mapping_round_trip(self):
        for square in range(32):
            row, col = square_to_rc(square)
            self.assertEqual((row + col) % 2, 1)
            self.assertEqual(rc_to_square(row, col), square)

    def test_light_square_and_invalid_coordinates(self):
        self.assertIsNone(rc_to_square(0, 0))
        with self.assertRaises(ValueError):
            rc_to_square(8, 1)
        with self.assertRaises(ValueError):
            square_to_rc(32)

    def test_initial_board(self):
        board = initial_board()
        self.assertEqual(len(board), 32)
        self.assertEqual(board.count(1), 12)
        self.assertEqual(board.count(-1), 12)
        self.assertEqual(board[12:20], [0] * 8)

    def test_encode_is_stable_and_independent(self):
        board = initial_board()
        first = encode(board)
        second = encode(board)
        self.assertEqual(first.dtype, np.dtype(np.int8))
        np.testing.assert_array_equal(first, second)
        first[0] = 0
        self.assertEqual(board[0], 1)
        self.assertEqual(second[0], 1)

    def test_encode_rejects_invalid_board(self):
        with self.assertRaises(ValueError):
            encode([0] * 31)
        with self.assertRaises(ValueError):
            encode([0] * 31 + [3])

    def test_format_board_is_readable_and_non_mutating(self):
        board = initial_board()
        before = board.copy()
        rendered = format_board(board)

        self.assertEqual(board, before)
        self.assertEqual(len(rendered.splitlines()), 10)
        self.assertIn("0 |   b   b   b   b", rendered)
        self.assertIn("3 | .   .   .   .  ", rendered)
        self.assertIn("7 | w   w   w   w  ", rendered)
        self.assertIn("b/B = Black, w/W = White", rendered)


if __name__ == "__main__":
    unittest.main()

