import tempfile
import unittest
from pathlib import Path

from checkers.board import initial_board
from checkers.game import play_game
from checkers.moves import legal_moves
from checkers.visualize import (
    board_to_svg,
    replay_to_html,
    write_board_svg,
    write_replay_html,
)


def first_legal(board, player):
    return legal_moves(board, player)[0]


class VisualizationTests(unittest.TestCase):
    def test_board_svg_is_standalone_and_non_mutating(self):
        board = initial_board()
        before = board.copy()
        svg = board_to_svg(board, (8, 12))
        self.assertEqual(board, before)
        self.assertTrue(svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"'))
        self.assertEqual(svg.count("<rect "), 65)
        self.assertEqual(svg.count("<circle "), 48)
        self.assertIn("<polyline", svg)

    def test_replay_html_contains_record_and_controls(self):
        result = play_game(first_legal, first_legal, max_plies=3)
        document = replay_to_html(result, title="Demo <Final>")
        self.assertIn("&lt;Final&gt;", document)
        self.assertIn('id="timeline"', document)
        self.assertIn('const game = {"winner":0,"plies":3', document)
        self.assertIn("Flip board", document)
        self.assertIn('<option value="5">5×</option>', document)
        self.assertIn("baseInterval/Number(speed.value)", document)

    def test_writers_create_slide_ready_files(self):
        result = play_game(first_legal, first_legal, max_plies=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            svg_path = write_board_svg(result["boards"][-1], root / "frame.svg")
            html_path = write_replay_html(result, root / "replay.html")
            self.assertTrue(svg_path.read_text().startswith("<svg"))
            self.assertIn("<!doctype html>", html_path.read_text())

    def test_invalid_record_is_rejected(self):
        with self.assertRaises(ValueError):
            replay_to_html({"winner": 0, "plies": 1, "moves": [], "boards": []})


if __name__ == "__main__":
    unittest.main()

