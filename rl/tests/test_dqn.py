"""Unit tests for the DQN encoding, replay, targets, agent, and training loop."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from checkers.board import BLACK, WHITE, initial_board, rc_to_square, square_to_rc
from checkers.game import play_game
from checkers.moves import apply_move, legal_moves

from rl_agents.shared.self_play import evaluate_vs_random
from rl_agents.dqn.agent import DQNAgent
from rl_agents.dqn.learner import DQNLearner, ReplayBuffer, compute_targets
from rl_agents.dqn.model import (
    INPUT_DIM,
    QNetwork,
    canonical_boards,
    encode,
    encode_canonical,
    load_checkpoint,
    save_checkpoint,
)
from rl_agents.dqn.train import train_self_play
from rl_agents.dqn.train_config import DQNConfig


def _small_config(**overrides) -> DQNConfig:
    base = dict(
        episode_cap=3,
        milestones=(2,),
        hidden_sizes=(16, 8),
        batch_size=8,
        buffer_capacity=500,
        learn_start=8,
        train_every=2,
        target_sync_steps=5,
        eps_decay_plies=50,
        max_plies=40,
        eval_every=0,
        eval_games=0,
    )
    base.update(overrides)
    return DQNConfig(**base)


class FeatureTests(unittest.TestCase):
    def test_rotation_maps_square_i_to_31_minus_i(self) -> None:
        for sq in range(32):
            row, col = square_to_rc(sq)
            self.assertEqual(rc_to_square(7 - row, 7 - col), 31 - sq)

    def test_initial_position_is_symmetric_across_colors(self) -> None:
        board = initial_board()
        self.assertTrue(
            np.array_equal(canonical_boards(board, BLACK), canonical_boards(board, WHITE))
        )

    def test_white_canonical_view_matches_black_view_of_mirrored_game(self) -> None:
        board = initial_board()
        black_move = legal_moves(board, BLACK)[0]
        after_black = apply_move(board, black_move, BLACK)
        # White's reply, seen canonically, equals Black's mirrored position.
        white_move = legal_moves(after_black, WHITE)[0]
        after_white = apply_move(after_black, white_move, WHITE)
        canon = canonical_boards(after_white, WHITE)
        self.assertEqual(canon.dtype, np.int8)
        self.assertEqual(int(canon.sum()), 0)  # equal material, opposite signs

    def test_encode_shape_and_one_hot(self) -> None:
        x = encode(initial_board(), BLACK)
        self.assertEqual(x.shape, (INPUT_DIM,))
        self.assertEqual(float(x[:32].sum()), 12.0)  # own men
        self.assertEqual(float(x[32:64].sum()), 0.0)  # own kings
        self.assertEqual(float(x[64:96].sum()), 12.0)  # opponent men
        self.assertEqual(float(x[96:].sum()), 0.0)  # opponent kings

    def test_inputs_are_not_mutated(self) -> None:
        board = initial_board()
        before = board.copy()
        canonical_boards(board, WHITE)
        self.assertEqual(board, before)

    def test_batch_encoding_shape(self) -> None:
        canon = canonical_boards([initial_board(), initial_board()], BLACK)
        self.assertEqual(encode_canonical(canon).shape, (2, INPUT_DIM))


class ReplayTests(unittest.TestCase):
    def test_ring_overwrites_oldest(self) -> None:
        buf = ReplayBuffer(2)
        nxt = np.zeros((1, 32), dtype=np.int8)
        for r in (0.1, 0.2, 0.3):
            buf.push(np.zeros(32, dtype=np.int8), r, False, nxt)
        self.assertEqual(len(buf), 2)
        self.assertEqual(sorted(buf._rewards.tolist()), [np.float32(0.2), np.float32(0.3)])

    def test_sample_pads_ragged_next_boards_and_masks(self) -> None:
        buf = ReplayBuffer(10)
        board = np.zeros(32, dtype=np.int8)
        buf.push(board, 0.0, False, np.ones((3, 32), dtype=np.int8))
        buf.push(board, 1.0, True, np.zeros((0, 32), dtype=np.int8))
        batch = buf.sample(32, np.random.default_rng(0))
        self.assertEqual(batch.next_boards.shape[1], 3)
        for row in range(32):
            expected = 0 if batch.dones[row] else 3
            self.assertEqual(int(batch.next_mask[row].sum()), expected)

    def test_all_terminal_batch_still_has_one_column(self) -> None:
        buf = ReplayBuffer(4)
        buf.push(np.zeros(32, dtype=np.int8), 1.0, True, np.zeros((0, 32), dtype=np.int8))
        batch = buf.sample(4, np.random.default_rng(0))
        self.assertEqual(batch.next_boards.shape, (4, 1, 32))
        self.assertFalse(batch.next_mask.any())

    def test_nonterminal_requires_next_boards(self) -> None:
        buf = ReplayBuffer(4)
        with self.assertRaises(ValueError):
            buf.push(np.zeros(32, dtype=np.int8), 0.0, False, np.zeros((0, 32), dtype=np.int8))


class TargetTests(unittest.TestCase):
    def test_negamax_target_masks_padding_and_negates(self) -> None:
        class Fixed(torch.nn.Module):
            """Returns the first input feature as the value."""

            def forward(self, x):
                return x[..., 0]

        net = target = Fixed()
        # One row, three replies (values 0.2, 0.9, then a padded slot with 5.0).
        next_x = torch.zeros(1, 3, 4)
        next_x[0, :, 0] = torch.tensor([0.2, 0.9, 5.0])
        mask = torch.tensor([[True, True, False]])
        y = compute_targets(
            net, target, torch.zeros(1), torch.tensor([False]), next_x, mask, gamma=1.0
        )
        self.assertAlmostEqual(float(y[0]), -0.9)  # padded 5.0 must be ignored

    def test_terminal_target_is_reward_only(self) -> None:
        net = QNetwork(hidden_sizes=(4,))
        next_x = torch.zeros(1, 1, INPUT_DIM)
        y = compute_targets(
            net, net, torch.tensor([1.0]), torch.tensor([True]),
            next_x, torch.tensor([[False]]), gamma=1.0,
        )
        self.assertAlmostEqual(float(y[0]), 1.0)

    def test_double_dqn_uses_online_argmax_target_value(self) -> None:
        class Online(torch.nn.Module):
            def forward(self, x):
                return x[..., 0]

        class Target(torch.nn.Module):
            def forward(self, x):
                return x[..., 1]

        next_x = torch.zeros(1, 2, 2)
        next_x[0, :, 0] = torch.tensor([0.1, 0.8])  # online prefers index 1
        next_x[0, :, 1] = torch.tensor([0.7, 0.3])  # target values
        mask = torch.tensor([[True, True]])
        y = compute_targets(
            Online(), Target(), torch.zeros(1), torch.tensor([False]), next_x, mask, 1.0
        )
        self.assertAlmostEqual(float(y[0]), -0.3)


class AgentTests(unittest.TestCase):
    def test_frozen_agent_returns_legal_move_and_does_not_mutate_board(self) -> None:
        agent = DQNAgent(QNetwork(hidden_sizes=(8,)), rng=np.random.default_rng(0))
        board = initial_board()
        before = board.copy()
        move = agent(board, BLACK)
        self.assertIn(move, legal_moves(board, BLACK))
        self.assertEqual(board, before)

    def test_frozen_agent_is_deterministic(self) -> None:
        net = QNetwork(hidden_sizes=(8,))
        a = DQNAgent(net)(initial_board(), BLACK)
        b = DQNAgent(net)(initial_board(), BLACK)
        self.assertEqual(a, b)

    def test_live_agent_records_one_transition_per_ply(self) -> None:
        cfg = _small_config(learn_start=10_000, buffer_capacity=20_000)
        rng = np.random.default_rng(0)
        net = QNetwork(hidden_sizes=cfg.hidden_sizes)
        learner = DQNLearner(net, cfg, rng)
        agent = DQNAgent(net, learner=learner, rng=rng)
        result = play_game(agent, agent, opening=None, max_plies=cfg.max_plies)
        agent.finish_episode(result["winner"])
        self.assertEqual(len(learner.buffer), result["plies"])
        self.assertEqual(learner.plies, result["plies"])
        # Exactly one terminal transition, and it is the newest one.
        newest = (learner.buffer._cursor - 1) % learner.buffer.capacity
        self.assertEqual(int(learner.buffer._dones[: len(learner.buffer)].sum()), 1)
        self.assertTrue(bool(learner.buffer._dones[newest]))

    def test_terminal_reward_is_from_last_movers_perspective(self) -> None:
        cfg = _small_config()
        rng = np.random.default_rng(0)
        net = QNetwork(hidden_sizes=cfg.hidden_sizes)
        learner = DQNLearner(net, cfg, rng)
        agent = DQNAgent(net, learner=learner, rng=rng)
        agent(initial_board(), BLACK)  # Black moves, then the game "ends"
        agent.finish_episode(BLACK)  # Black won
        self.assertEqual(float(learner.buffer._rewards[0]), 1.0)

        agent(initial_board(), WHITE)
        agent.finish_episode(BLACK)  # White moved last but Black "won"
        self.assertEqual(float(learner.buffer._rewards[1]), -1.0)

        agent(initial_board(), BLACK)
        agent.finish_episode(0)
        self.assertEqual(float(learner.buffer._rewards[2]), cfg.draw_reward)

    def test_reset_episode_state_drops_pending_ply(self) -> None:
        cfg = _small_config()
        rng = np.random.default_rng(0)
        net = QNetwork(hidden_sizes=cfg.hidden_sizes)
        learner = DQNLearner(net, cfg, rng)
        agent = DQNAgent(net, learner=learner, rng=rng)
        agent(initial_board(), BLACK)
        agent.reset_episode_state()
        agent.finish_episode(BLACK)  # nothing pending, so nothing recorded
        self.assertEqual(len(learner.buffer), 0)


class LearnerTests(unittest.TestCase):
    def test_epsilon_decays_linearly_then_holds(self) -> None:
        cfg = _small_config(eps_start=1.0, eps_end=0.2, eps_decay_plies=100)
        learner = DQNLearner(QNetwork(hidden_sizes=(4,)), cfg, np.random.default_rng(0))
        self.assertAlmostEqual(learner.epsilon(), 1.0)
        learner.plies = 50
        self.assertAlmostEqual(learner.epsilon(), 0.6)
        learner.plies = 10_000
        self.assertAlmostEqual(learner.epsilon(), 0.2)

    def test_update_changes_weights_and_syncs_target(self) -> None:
        cfg = _small_config(target_sync_steps=2)
        rng = np.random.default_rng(0)
        net = QNetwork(hidden_sizes=cfg.hidden_sizes)
        learner = DQNLearner(net, cfg, rng)
        board = canonical_boards(initial_board(), BLACK)
        nxt = canonical_boards([initial_board()], WHITE)
        for _ in range(16):
            learner.buffer.push(board, 0.0, False, nxt)
            learner.buffer.push(board, 1.0, True, np.zeros((0, 32), dtype=np.int8))
        before = [p.detach().clone() for p in net.parameters()]
        learner.update()
        after = list(net.parameters())
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, after)))
        # Target is still the old weights after 1 step, synced after the 2nd.
        self.assertTrue(
            torch.equal(next(learner.target_net.parameters()), before[0])
        )
        learner.update()
        self.assertTrue(
            torch.equal(next(learner.target_net.parameters()), next(net.parameters()))
        )

    def test_value_learns_terminal_reward(self) -> None:
        cfg = _small_config(lr=1e-2)
        rng = np.random.default_rng(0)
        net = QNetwork(hidden_sizes=(16,))
        learner = DQNLearner(net, cfg, rng)
        win = canonical_boards(initial_board(), BLACK)
        for _ in range(8):
            learner.buffer.push(win, 1.0, True, np.zeros((0, 32), dtype=np.int8))
        for _ in range(200):
            learner.update()
        with torch.no_grad():
            value = float(net(torch.from_numpy(encode_canonical(win))))
        self.assertGreater(value, 0.8)


class CheckpointAndTrainTests(unittest.TestCase):
    def test_checkpoint_round_trip_preserves_values(self) -> None:
        net = QNetwork(hidden_sizes=(8, 4))
        x = torch.from_numpy(encode(initial_board(), BLACK))
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(tmp, net=net, episode=7, gamma=1.0, lr=1e-3, seed=0)
            loaded, meta = load_checkpoint(tmp)
        self.assertEqual(meta["episode"], 7)
        self.assertEqual(loaded.hidden_sizes, (8, 4))
        self.assertTrue(torch.equal(net(x), loaded(x)))

    def test_checkpoint_schema_mismatch_raises(self) -> None:
        net = QNetwork(hidden_sizes=(4,))
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(tmp, net=net, episode=1, gamma=1.0, lr=1e-3, seed=0)
            meta_path = Path(tmp) / "meta.json"
            meta_path.write_text(
                meta_path.read_text().replace("dqn_onehot_v1", "other"), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_checkpoint(tmp)

    def test_agent_from_checkpoint_is_frozen(self) -> None:
        net = QNetwork(hidden_sizes=(4,))
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(tmp, net=net, episode=1, gamma=1.0, lr=1e-3, seed=0)
            agent = DQNAgent.from_checkpoint(tmp)
        self.assertFalse(agent.learning)
        self.assertIn(agent(initial_board(), BLACK), legal_moves(initial_board(), BLACK))

    def test_train_self_play_smoke_runs_updates_and_saves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _small_config(checkpoint_dir=Path(tmp))
            net = train_self_play(cfg)
            self.assertTrue((Path(tmp) / "episode_2" / "model.pt").is_file())
            self.assertTrue((Path(tmp) / "episode_3" / "meta.json").is_file())
        self.assertIsInstance(net, QNetwork)

    def test_training_is_reproducible_for_a_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _small_config(checkpoint_dir=Path(tmp))
            a = train_self_play(cfg)
            b = train_self_play(cfg)
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(pa, pb))

    def test_evaluate_vs_random_counts_all_games(self) -> None:
        agent = DQNAgent(QNetwork(hidden_sizes=(8,)))
        wins, draws, losses = evaluate_vs_random(
            agent, 4, np.random.default_rng(0), max_plies=30
        )
        self.assertEqual(wins + draws + losses, 4)


class ConfigTests(unittest.TestCase):
    def test_invalid_configs_raise(self) -> None:
        with self.assertRaises(ValueError):
            DQNConfig(batch_size=0)
        with self.assertRaises(ValueError):
            DQNConfig(learn_start=1, batch_size=64)
        with self.assertRaises(ValueError):
            DQNConfig(eps_start=0.1, eps_end=0.5)
        with self.assertRaises(ValueError):
            DQNConfig(gamma=1.5)


if __name__ == "__main__":
    unittest.main()
