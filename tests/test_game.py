import unittest

from checkers.game import play_game
from checkers.moves import apply_move, legal_moves
from checkers.openings import OPENINGS


def first_legal_agent(board, player):
    return legal_moves(board, player)[0]


class GameTests(unittest.TestCase):
    def test_complete_game_runs_end_to_end(self):
        result = play_game(first_legal_agent, first_legal_agent)

        self.assertIn(result["winner"], (-1, 0, 1))
        self.assertLessEqual(result["plies"], 200)
        self.assertEqual(len(result["moves"]), result["plies"])
        self.assertEqual(len(result["boards"]), result["plies"] + 1)

        board = result["boards"][0]
        player = 1
        for move, expected_board in zip(result["moves"], result["boards"][1:]):
            board = apply_move(board, move, player)
            self.assertEqual(board, expected_board)
            player = -player

    def test_max_plies_returns_draw_with_consistent_record(self):
        result = play_game(first_legal_agent, first_legal_agent, max_plies=4)
        self.assertEqual(result["winner"], 0)
        self.assertEqual(result["plies"], 4)
        self.assertEqual(len(result["moves"]), 4)
        self.assertEqual(len(result["boards"]), 5)

    def test_opening_is_recorded_and_white_moves_next(self):
        calls = []

        def recording_agent(board, player):
            calls.append(player)
            return legal_moves(board, player)[0]

        opening = list(OPENINGS[0])
        result = play_game(
            recording_agent, recording_agent, opening=opening, max_plies=4
        )

        self.assertEqual(result["moves"][:3], opening)
        self.assertEqual(calls, [-1])
        self.assertEqual(result["plies"], 4)

    def test_agent_cannot_mutate_engine_board(self):
        def mutating_agent(board, player):
            move = legal_moves(board, player)[0]
            board[:] = [0] * 32
            return move

        result = play_game(mutating_agent, mutating_agent, max_plies=2)
        self.assertEqual(result["plies"], 2)
        self.assertEqual(sum(piece != 0 for piece in result["boards"][-1]), 24)

    def test_invalid_agent_move_is_rejected(self):
        with self.assertRaises(ValueError):
            play_game(lambda _board, _player: (0, 1), first_legal_agent)

    def test_zero_ply_game_never_calls_agents(self):
        def unexpected_agent(_board, _player):
            raise AssertionError("agent should not be called")

        result = play_game(unexpected_agent, unexpected_agent, max_plies=0)
        self.assertEqual(result["winner"], 0)
        self.assertEqual(result["plies"], 0)
        self.assertEqual(len(result["boards"]), 1)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            play_game(None, first_legal_agent)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            play_game(first_legal_agent, first_legal_agent, max_plies=-1)
        with self.assertRaises(ValueError):
            play_game(
                first_legal_agent,
                first_legal_agent,
                opening=list(OPENINGS[0]),
                max_plies=2,
            )


if __name__ == "__main__":
    unittest.main()

