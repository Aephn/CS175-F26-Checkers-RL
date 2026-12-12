import unittest

from checkers.board import BLACK, initial_board
from checkers.moves import apply_move, legal_moves


def perft(board, player, depth):
    if depth == 0:
        return 1
    return sum(
        perft(apply_move(board, move, player), -player, depth - 1)
        for move in legal_moves(board, player)
    )


class PerftTests(unittest.TestCase):
    def test_start_position_depths_one_through_four(self):
        # Published/common English-checkers start-position regression counts.
        expected = {1: 7, 2: 49, 3: 302, 4: 1469}
        board = initial_board()
        actual = {depth: perft(board, BLACK, depth) for depth in expected}
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()

