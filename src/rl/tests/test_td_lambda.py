"""Unit tests for TD(lambda) features, updates, and checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from checkers.board import initial_board
from checkers.game import play_game
from checkers.moves import legal_moves

from rl_agents.td.agent import TDAgent
from rl_agents.td.learner import TDLambdaUpdater
from rl_agents.td.model import (
    FEATURE_DIM,
    FEATURE_SCHEMA_ID,
    LinearValueFunction,
    feature_vector,
    load_checkpoint,
    save_checkpoint,
)
from rl_agents.td.train import train_self_play
from rl_agents.td.train_config import TrainConfig


class FeatureTests(unittest.TestCase):
    def test_initial_board_features_shape_and_bias(self) -> None:
        phi = feature_vector(initial_board())
        self.assertEqual(phi.shape, (FEATURE_DIM,))
        self.assertEqual(phi[-1], 1.0)
        self.assertAlmostEqual(phi[0], 1.0)  # 12 black men / 12
        self.assertAlmostEqual(phi[2], 1.0)  # 12 white men / 12
        self.assertAlmostEqual(phi[9], 1.0)  # 24 / 24


class TDUpdateTests(unittest.TestCase):
    def test_terminal_update_moves_weights(self) -> None:
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        updater = TDLambdaUpdater(value_func, alpha=0.1, lambda_=0.0, gamma=1.0)
        phi = feature_vector(initial_board())
        updater.terminal_step(phi_s=phi, v_s=0.0, reward=1.0)
        self.assertTrue(np.allclose(value_func.w, 0.1 * phi))

    def test_online_step_accumulates_traces_with_lambda(self) -> None:
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        updater = TDLambdaUpdater(value_func, alpha=0.1, lambda_=0.5, gamma=1.0)
        phi_s = np.zeros(FEATURE_DIM)
        phi_s[0] = 1.0
        phi_sp = np.zeros(FEATURE_DIM)
        phi_sp[1] = 1.0
        updater.step(phi_s=phi_s, v_s=0.0, v_sp=0.0, reward=0.0)
        self.assertTrue(np.allclose(updater.z, phi_s))
        updater.step(phi_s=phi_sp, v_s=0.0, v_sp=0.0, reward=1.0)
        expected_z = 0.5 * phi_s + phi_sp
        self.assertTrue(np.allclose(updater.z, expected_z))
        self.assertTrue(np.allclose(value_func.w, 0.1 * 1.0 * expected_z))

    def test_non_finite_weights_abort(self) -> None:
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        updater = TDLambdaUpdater(value_func, alpha=1.0, lambda_=0.0, gamma=1.0)
        phi = np.full(FEATURE_DIM, np.nan)
        with self.assertRaises(RuntimeError):
            updater.terminal_step(phi_s=phi, v_s=0.0, reward=1.0)

    def test_finish_episode_skips_when_no_prior(self) -> None:
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        agent = TDAgent(value_func, depth=1, learning=True)
        before = value_func.w.copy()
        agent.finish_episode(1.0)
        self.assertTrue(np.array_equal(before, value_func.w))


class CheckpointTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        value_func = LinearValueFunction.random(rng, scale=0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_1"
            save_checkpoint(
                path,
                value_func=value_func,
                episode=1,
                depth=3,
                alpha=0.01,
                lambda_=0.7,
                gamma=1.0,
                seed=0,
            )
            loaded, meta = load_checkpoint(path)
            self.assertEqual(meta["feature_schema_id"], FEATURE_SCHEMA_ID)
            self.assertTrue(np.allclose(loaded.w, value_func.w))

    def test_schema_mismatch_rejects(self) -> None:
        rng = np.random.default_rng(0)
        value_func = LinearValueFunction.random(rng, scale=0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_1"
            save_checkpoint(
                path,
                value_func=value_func,
                episode=1,
                depth=3,
                alpha=0.01,
                lambda_=0.7,
                gamma=1.0,
                seed=0,
            )
            meta_path = path / "meta.json"
            text = meta_path.read_text(encoding="utf-8").replace(
                FEATURE_SCHEMA_ID, "wrong_schema"
            )
            meta_path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_checkpoint(path)


class AgentIntegrationTests(unittest.TestCase):
    def test_frozen_agents_play_without_weight_change(self) -> None:
        rng = np.random.default_rng(1)
        value_func = LinearValueFunction.random(rng, scale=0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_1"
            save_checkpoint(
                path,
                value_func=value_func,
                episode=1,
                depth=2,
                alpha=0.01,
                lambda_=0.7,
                gamma=1.0,
                seed=1,
            )
            black = TDAgent.from_checkpoint(path, learning=False, depth=2)
            white = TDAgent.from_checkpoint(path, learning=False, depth=2)
            before_black = black.value_func.w.copy()
            before_white = white.value_func.w.copy()
            result = play_game(black, white, max_plies=40)
            self.assertIn(result["winner"], (-1, 0, 1))
            self.assertTrue(np.array_equal(before_black, black.value_func.w))
            self.assertTrue(np.array_equal(before_white, white.value_func.w))

    def test_epsilon_one_plays_random_legal_moves(self) -> None:
        board = initial_board()
        legal = legal_moves(board, 1)
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        agent = TDAgent(
            value_func,
            depth=1,
            learning=False,
            epsilon=1.0,
            rng=np.random.default_rng(0),
        )
        picks = {agent(board, 1) for _ in range(200)}
        self.assertTrue(picks <= set(legal))
        self.assertGreater(len(picks), 1)

    def test_epsilon_zero_is_deterministic(self) -> None:
        board = initial_board()
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        agent = TDAgent(value_func, depth=1, learning=False, epsilon=0.0)
        self.assertEqual(len({agent(board, 1) for _ in range(20)}), 1)

    def test_invalid_epsilon_rejected(self) -> None:
        value_func = LinearValueFunction(np.zeros(FEATURE_DIM))
        with self.assertRaises(ValueError):
            TDAgent(value_func, depth=1, epsilon=1.5)
        with self.assertRaises(ValueError):
            TrainConfig(epsilon=-0.1)

    def test_short_self_play_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = TrainConfig(
                episode_cap=2,
                milestones=(),
                depth=1,
                seed=0,
                max_plies=30,
                checkpoint_dir=Path(tmp),
            )
            rng = np.random.default_rng(0)
            before = LinearValueFunction.random(rng, scale=0.01).w.copy()
            value_func = train_self_play(config)
            self.assertEqual(value_func.w.shape, (FEATURE_DIM,))
            self.assertFalse(np.allclose(before, value_func.w))
            self.assertTrue((Path(tmp) / "episode_2" / "weights.npy").is_file())

    def test_milestone_saves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = TrainConfig(
                episode_cap=3,
                milestones=(1, 3),
                depth=1,
                seed=0,
                max_plies=20,
                checkpoint_dir=Path(tmp),
            )
            train_self_play(config)
            self.assertTrue((Path(tmp) / "episode_1" / "weights.npy").is_file())
            self.assertFalse((Path(tmp) / "episode_2" / "weights.npy").is_file())
            self.assertTrue((Path(tmp) / "episode_3" / "weights.npy").is_file())


if __name__ == "__main__":
    unittest.main()
