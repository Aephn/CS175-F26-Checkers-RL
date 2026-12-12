import importlib.util
import unittest
from unittest.mock import patch

from checkers.game import play_game
from checkers.moves import legal_moves
from checkers.openings import OPENINGS
from checkers.openspiel import (
    OpenSpielAgent,
    OpenSpielUnavailableError,
    open_coord_to_square,
)

OPEN_SPIEL_INSTALLED = importlib.util.find_spec("pyspiel") is not None


def first_legal(board, player):
    return legal_moves(board, player)[0]


class OpenSpielTests(unittest.TestCase):
    def test_coordinate_conversion_matches_engine_numbering(self):
        self.assertEqual(open_coord_to_square("h8"), 28)
        self.assertEqual(open_coord_to_square("a1"), 3)

    def test_invalid_coordinate_is_rejected(self):
        for coordinate in ("", "a9", "z1", "a10", "b1"):
            with self.subTest(coordinate=coordinate):
                with self.assertRaises(ValueError):
                    open_coord_to_square(coordinate)

    def test_agent_validates_configuration_before_import(self):
        with self.assertRaises(ValueError):
            OpenSpielAgent("other")
        with self.assertRaises(ValueError):
            OpenSpielAgent("mcts", simulations=0)
        with self.assertRaises(ValueError):
            OpenSpielAgent("mcts", seed=-1)
        with self.assertRaises(ValueError):
            OpenSpielAgent("mcts", uct_c=float("nan"))

    def test_missing_dependency_has_install_instructions(self):
        with patch("builtins.__import__", side_effect=ImportError("missing")):
            with self.assertRaisesRegex(OpenSpielUnavailableError, "pip install open_spiel"):
                OpenSpielAgent("random")

    @unittest.skipUnless(OPEN_SPIEL_INSTALLED, "optional OpenSpiel is not installed")
    def test_random_agent_plays_both_colors_after_an_opening(self):
        opening = list(OPENINGS[0])
        as_white = play_game(
            first_legal,
            OpenSpielAgent("random", seed=1),
            opening=opening,
            max_plies=8,
        )
        as_black = play_game(
            OpenSpielAgent("random", seed=2),
            first_legal,
            opening=opening,
            max_plies=8,
        )
        self.assertEqual(as_white["plies"], 8)
        self.assertEqual(as_black["plies"], 8)


if __name__ == "__main__":
    unittest.main()

