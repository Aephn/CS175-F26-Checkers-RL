import random
import unittest

from checkers.board import initial_board
from checkers.moves import apply_move
from checkers.openings import OPENINGS, apply_opening, random_opening


class OpeningTests(unittest.TestCase):
    def test_dataset_has_full_unique_legal_deck(self):
        self.assertEqual(len(OPENINGS), 156)
        self.assertEqual(len(set(OPENINGS)), 156)
        final_positions = set()
        for opening in OPENINGS:
            board = initial_board()
            for player, move in zip((1, -1, 1), opening):
                board = apply_move(board, move, player)
            final_positions.add(tuple(board))
        self.assertEqual(len(final_positions), 156)

    def test_apply_opening_is_non_mutating(self):
        board = initial_board()
        before = board.copy()
        result = apply_opening(board, list(OPENINGS[0]))
        self.assertEqual(board, before)
        self.assertNotEqual(result, board)

    def test_random_opening_is_seeded_and_returns_copy(self):
        first = random_opening(random.Random(7))
        second = random_opening(random.Random(7))
        self.assertEqual(first, second)
        first[0] = (0, 0)
        self.assertEqual(second, random_opening(random.Random(7)))

    def test_invalid_opening_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_opening(initial_board(), list(OPENINGS[0][:2]))
        with self.assertRaises(ValueError):
            random_opening(object())


if __name__ == "__main__":
    unittest.main()

