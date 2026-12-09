"""Unit tests for the code shared by every architecture (no PyTorch needed)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from checkers.moves import legal_moves

from rl_agents.shared.checkpoints import (
    build_checkpoint_path,
    check_meta,
    read_checkpoint,
    write_checkpoint,
)
from rl_agents.shared.self_play import (
    BaseTrainConfig,
    evaluate_vs_random,
    random_player,
    run_self_play,
)
from rl_agents.td import TDAgent, LinearValueFunction
from rl_agents.td.model import FEATURE_DIM


class CheckpointHelperTests(unittest.TestCase):
    def test_build_checkpoint_path(self) -> None:
        self.assertEqual(build_checkpoint_path(Path("root"), 7), Path("root/episode_7"))

    def test_write_read_round_trip_leaves_no_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_1"
            write_checkpoint(
                path,
                weights_name="w.bin",
                write_weights=lambda p: p.write_bytes(b"abc"),
                meta={"k": 1},
            )
            weights_path, meta = read_checkpoint(path, weights_name="w.bin")
            self.assertEqual(weights_path.read_bytes(), b"abc")
            self.assertEqual(meta, {"k": 1})
            self.assertEqual(sorted(p.name for p in path.iterdir()), ["meta.json", "w.bin"])

    def test_incomplete_checkpoint_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_checkpoint(tmp, weights_name="w.bin")

    def test_check_meta_rejects_mismatch_and_missing_keys(self) -> None:
        check_meta({"a": 1, "b": 2}, a=1, b=2)
        with self.assertRaises(ValueError):
            check_meta({"a": 1}, a=2)
        with self.assertRaises(ValueError):
            check_meta({}, a=1)


class _RecordingAgent:
    """Minimal ``LearningAgent`` that plays the first legal move and logs calls."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.winners: list[int] = []

    def __call__(self, board, player):
        return legal_moves(board, player)[0]

    def reset_episode_state(self) -> None:
        self.events.append("reset")

    def finish_episode(self, winner: int, /) -> None:
        self.events.append("finish")
        self.winners.append(winner)


class SelfPlayLoopTests(unittest.TestCase):
    def test_loop_resets_finishes_saves_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BaseTrainConfig(
                episode_cap=3, milestones=(1, 99), max_plies=10, checkpoint_dir=Path(tmp)
            )
            agent = _RecordingAgent()
            saved: list[tuple[Path, int]] = []
            run_self_play(
                agent,
                cfg,
                save=lambda path, episode: saved.append((path, episode)),
                describe=lambda result: f"plies={result['plies']}",
            )
        # Each episode: reset, then finish. Milestone 99 exceeds the cap and is ignored.
        self.assertEqual(agent.events, ["reset", "finish"] * 3)
        self.assertEqual([episode for _, episode in saved], [1, 3])
        self.assertEqual(saved[0][0], Path(tmp) / "episode_1")
        self.assertTrue(all(w in (-1, 0, 1) for w in agent.winners))

    def test_after_episode_hook_runs_every_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BaseTrainConfig(episode_cap=2, max_plies=6, checkpoint_dir=Path(tmp))
            seen: list[int] = []
            run_self_play(
                _RecordingAgent(),
                cfg,
                save=lambda path, episode: None,
                describe=lambda result: "",
                after_episode=seen.append,
            )
        self.assertEqual(seen, [1, 2])

    def test_agent_error_resets_state_and_propagates(self) -> None:
        class Boom(_RecordingAgent):
            def __call__(self, board, player):
                raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = BaseTrainConfig(episode_cap=1, checkpoint_dir=Path(tmp))
            agent = Boom()
            with self.assertRaises(RuntimeError):
                run_self_play(
                    agent, cfg, save=lambda p, e: None, describe=lambda r: ""
                )
        self.assertEqual(agent.events, ["reset", "reset"])  # cleaned up after failure


class BaselineTests(unittest.TestCase):
    def test_random_player_returns_legal_moves(self) -> None:
        from checkers.board import initial_board

        player = random_player(np.random.default_rng(0))
        board = initial_board()
        self.assertTrue(
            all(player(board, 1) in legal_moves(board, 1) for _ in range(20))
        )

    def test_evaluate_vs_random_works_for_td_agents_too(self) -> None:
        agent = TDAgent(
            LinearValueFunction(np.zeros(FEATURE_DIM)), depth=1, learning=False
        )
        wins, draws, losses = evaluate_vs_random(
            agent, 4, np.random.default_rng(0), max_plies=30
        )
        self.assertEqual(wins + draws + losses, 4)


class BaseConfigTests(unittest.TestCase):
    def test_invalid_base_configs_raise(self) -> None:
        with self.assertRaises(ValueError):
            BaseTrainConfig(episode_cap=0)
        with self.assertRaises(ValueError):
            BaseTrainConfig(max_plies=0)
        with self.assertRaises(ValueError):
            BaseTrainConfig(seed=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BaseTrainConfig(milestones=(0,))


if __name__ == "__main__":
    unittest.main()
