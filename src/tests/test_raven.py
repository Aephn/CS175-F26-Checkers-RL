import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from checkers.board import BLACK, initial_board
from checkers.game import play_game
from checkers.moves import legal_moves
from checkers.openings import OPENINGS
from checkers.raven import RavenAgent, RavenProtocolError, RavenUnavailableError

# This file lives in src/tests/, so the repo root is parents[2].
DEFAULT_RAVEN_PATH = Path(__file__).resolve().parents[2] / "external" / "raven-checkers"
RAVEN_PATH = os.environ.get("RAVEN_CHECKERS_PATH")
if RAVEN_PATH is None and (DEFAULT_RAVEN_PATH / "game" / "checkers.py").is_file():
    RAVEN_PATH = str(DEFAULT_RAVEN_PATH)


def first_legal(board, player):
    return legal_moves(board, player)[0]


class _FakeProcess:
    def __init__(self, move):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(
            json.dumps({"ready": True, "protocol": 1, "version": "test"})
            + "\n"
            + json.dumps({"moves": [move]})
            + "\n"
        )
        self.stderr = io.StringIO()
        self._returncode = None

    def poll(self):
        return self._returncode

    def terminate(self):
        self._returncode = 0

    def kill(self):
        self._returncode = -9

    def wait(self, timeout=None):
        self._returncode = 0
        return 0


class RavenTests(unittest.TestCase):
    def test_configuration_is_validated_before_starting_worker(self):
        with self.assertRaises(ValueError):
            RavenAgent("missing", depth=0)
        with self.assertRaises(ValueError):
            RavenAgent("missing", seed=-1)

    def test_missing_checkout_has_install_guidance(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "checkers.raven._default_raven_path", return_value=Path("/missing")
            ):
                with self.assertRaisesRegex(RavenUnavailableError, "git submodule"):
                    RavenAgent()

    def test_adapter_accepts_a_legal_worker_move(self):
        with patch("checkers.raven._resolve_raven_path", return_value=Path("/raven")):
            with patch("checkers.raven.subprocess.Popen", return_value=_FakeProcess([8, 12])):
                with RavenAgent(depth=1) as agent:
                    self.assertEqual(agent(initial_board(), BLACK), (8, 12))
                    self.assertEqual(agent.version, "test")

    def test_adapter_rejects_an_illegal_worker_move(self):
        with patch("checkers.raven._resolve_raven_path", return_value=Path("/raven")):
            with patch("checkers.raven.subprocess.Popen", return_value=_FakeProcess([0, 1])):
                with RavenAgent(depth=1) as agent:
                    with self.assertRaisesRegex(RavenProtocolError, "illegal"):
                        agent(initial_board(), BLACK)

    @unittest.skipUnless(RAVEN_PATH, "Raven submodule is not initialized")
    def test_live_raven_plays_both_colors_after_an_opening(self):
        opening = list(OPENINGS[0])
        as_white = play_game(
            first_legal,
            RavenAgent(RAVEN_PATH, depth=1, seed=1),
            opening=opening,
            max_plies=8,
        )
        as_black = play_game(
            RavenAgent(RAVEN_PATH, depth=1, seed=2),
            first_legal,
            opening=opening,
            max_plies=8,
        )
        self.assertEqual(as_white["plies"], 8)
        self.assertEqual(as_black["plies"], 8)


if __name__ == "__main__":
    unittest.main()

