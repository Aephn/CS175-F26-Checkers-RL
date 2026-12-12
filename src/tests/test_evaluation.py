import unittest

from checkers.evaluation import AdjudicatedDraw, paired_opening_gauntlet
from checkers.moves import legal_moves
from checkers.openings import OPENINGS


def first_factory(_game_index):
    return lambda board, player: legal_moves(board, player)[0]


def last_factory(_game_index):
    return lambda board, player: legal_moves(board, player)[-1]


class EvaluationTests(unittest.TestCase):
    def test_gauntlet_plays_both_colors_per_opening(self):
        summary = paired_opening_gauntlet(
            first_factory, last_factory, OPENINGS[:2], max_plies=4
        )
        self.assertEqual(summary["games"], 4)
        self.assertEqual(summary["openings"], 2)
        self.assertEqual(
            summary["wins"] + summary["draws"] + summary["losses"], 4
        )
        self.assertEqual(sum(summary["by_color"]["black"].values()), 2)
        self.assertEqual(sum(summary["by_color"]["white"].values()), 2)

    def test_gauntlet_validates_inputs(self):
        with self.assertRaises(ValueError):
            paired_opening_gauntlet(first_factory, last_factory, [])
        with self.assertRaises(ValueError):
            paired_opening_gauntlet(first_factory, last_factory, OPENINGS[:1], max_plies=2)

    def test_external_draw_boundary_is_reported(self):
        def draw_factory(_game_index):
            def draw_agent(_board, _player):
                raise AdjudicatedDraw("external draw")

            return draw_agent

        summary = paired_opening_gauntlet(
            first_factory, draw_factory, OPENINGS[:1], max_plies=5
        )
        self.assertEqual(summary["draws"], 2)
        self.assertEqual(summary["adjudicated_draws"], 2)


if __name__ == "__main__":
    unittest.main()

