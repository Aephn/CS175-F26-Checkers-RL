"""DQN learning machinery: replay buffer, target network, and gradient steps.

Replay
------
One transition per ply, from the mover's point of view:

* ``board``: canonical afterstate right after the mover's move (int8, 32).
* ``reward``: terminal result for the mover (win +1, draw ``draw_reward``,
  loss -1), otherwise 0.
* ``done``: True when this move ended the game.
* ``next_boards``: canonical afterstates of every legal reply available to the
  *opponent*, each from the opponent's perspective (shape (k, 32)). Empty when
  ``done``. The bootstrap target needs the best of these replies.

Boards are stored as compact int8 and one-hot encoded only when a batch is
built, which keeps memory small even though ``next_boards`` is ragged.

Learner
-------
``DQNLearner`` owns the pieces that change the network: the replay buffer, a
periodically synced target network, the optimizer, and the epsilon schedule.
``DQNAgent`` feeds it one transition per ply and calls ``on_ply`` so updates
happen online during self-play.

Targets use the negamax form for a zero-sum game. A transition stores the
mover's afterstate; the opponent then replies, so the mover's value is the
*negative* of the opponent's best reply value:

    done:      y = r
    otherwise: y = r - gamma * max_{a'} Q_target(afterstate(s', a'))

with ``a'`` chosen by the online network (Double DQN) among the opponent's
legal replies only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from checkers.board import PLAYABLE_SQUARES
from rl_agents.dqn.model import QNetwork, encode_canonical
from rl_agents.dqn.train_config import DQNConfig

_MASKED = -1e9


"""REPLAY BUFFER"""


@dataclass
class Batch:
    """A padded training batch (all arrays are numpy).

    boards: (B, 32) int8 canonical afterstates.
    rewards: (B,) float32.
    dones: (B,) bool.
    next_boards: (B, K, 32) int8 opponent-reply afterstates, zero padded.
    next_mask: (B, K) bool, True where ``next_boards`` holds a real reply.
    """

    boards: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    next_boards: np.ndarray
    next_mask: np.ndarray


class ReplayBuffer:
    """Fixed-capacity ring buffer with uniform sampling."""

    def __init__(self, capacity: int) -> None:
        """Create an empty buffer holding at most ``capacity`` transitions."""
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._boards = np.zeros((capacity, PLAYABLE_SQUARES), dtype=np.int8)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=bool)
        self._next: list[np.ndarray | None] = [None] * capacity
        self._size = 0
        self._cursor = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        board: np.ndarray,
        reward: float,
        done: bool,
        next_boards: np.ndarray,
    ) -> None:
        """Store one transition, overwriting the oldest when full.

        board: canonical afterstate, shape (32,).
        reward: result for the mover (0 unless ``done``).
        done: whether the move ended the game.
        next_boards: opponent-reply afterstates, shape (k, 32). Use shape
            (0, 32) for terminal transitions.
        """
        next_boards = np.asarray(next_boards, dtype=np.int8)
        if next_boards.ndim != 2 or next_boards.shape[1] != PLAYABLE_SQUARES:
            raise ValueError("next_boards must have shape (k, 32)")
        if not done and len(next_boards) == 0:
            raise ValueError("non-terminal transitions need at least one next board")
        i = self._cursor
        self._boards[i] = board
        self._rewards[i] = reward
        self._dones[i] = done
        self._next[i] = next_boards.copy()
        self._cursor = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        """Draw ``batch_size`` transitions uniformly (with replacement)."""
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = rng.integers(0, self._size, size=batch_size)
        nexts = [self._next[i] for i in idx]
        width = max(1, max(len(n) for n in nexts))  # avoid K == 0
        next_boards = np.zeros((batch_size, width, PLAYABLE_SQUARES), dtype=np.int8)
        next_mask = np.zeros((batch_size, width), dtype=bool)
        for row, n in enumerate(nexts):
            next_boards[row, : len(n)] = n
            next_mask[row, : len(n)] = True
        return Batch(
            boards=self._boards[idx].copy(),
            rewards=self._rewards[idx].copy(),
            dones=self._dones[idx].copy(),
            next_boards=next_boards,
            next_mask=next_mask,
        )


"""TARGETS AND LEARNER"""


def compute_targets(
    net: QNetwork,
    target_net: QNetwork,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    next_x: torch.Tensor,
    next_mask: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Return Double-DQN negamax targets of shape (B,).

    rewards: (B,) mover reward. dones: (B,) bool. next_x: (B, K, D) encoded
    opponent-reply afterstates. next_mask: (B, K) bool, True for real replies.
    """
    with torch.no_grad():
        online_next = net(next_x).masked_fill(~next_mask, _MASKED)  # (B, K)
        best = online_next.argmax(dim=1, keepdim=True)  # (B, 1)
        target_next = target_net(next_x).gather(1, best).squeeze(1)  # (B,)
        bootstrap = -gamma * target_next
        return rewards + torch.where(dones, torch.zeros_like(bootstrap), bootstrap)


class DQNLearner:
    """Replay buffer, target network, optimizer, and exploration schedule."""

    def __init__(
        self,
        net: QNetwork,
        config: DQNConfig,
        rng: np.random.Generator,
    ) -> None:
        """Wrap ``net`` for training.

        net: online network that the agent also acts with. Updated in place.
        config: hyperparameters for this run.
        rng: generator used for replay sampling.
        """
        self.net = net
        self.config = config
        self.rng = rng
        self.target_net = copy.deepcopy(net)
        self.target_net.requires_grad_(False)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_capacity)
        self.plies = 0
        self.updates = 0
        self.last_loss: float | None = None

    def epsilon(self) -> float:
        """Current exploration rate, decaying linearly with plies played."""
        cfg = self.config
        frac = min(1.0, self.plies / cfg.eps_decay_plies)
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    def on_ply(self) -> None:
        """Count one ply and run a gradient step when one is due."""
        self.plies += 1
        cfg = self.config
        if len(self.buffer) >= cfg.learn_start and self.plies % cfg.train_every == 0:
            self.update()

    def update(self) -> float:
        """Run one gradient step on a sampled batch and return its loss."""
        cfg = self.config
        batch: Batch = self.buffer.sample(cfg.batch_size, self.rng)
        x = torch.from_numpy(encode_canonical(batch.boards))
        next_x = torch.from_numpy(encode_canonical(batch.next_boards))
        rewards = torch.from_numpy(batch.rewards)
        dones = torch.from_numpy(batch.dones)
        next_mask = torch.from_numpy(batch.next_mask)

        targets = compute_targets(
            self.net, self.target_net, rewards, dones, next_x, next_mask, cfg.gamma
        )
        loss = F.smooth_l1_loss(self.net(x), targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite DQN loss, aborting training")

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        self.updates += 1
        if self.updates % cfg.target_sync_steps == 0:
            self.sync_target()
        self.last_loss = float(loss.item())
        return self.last_loss

    def sync_target(self) -> None:
        """Copy the online weights into the target network."""
        self.target_net.load_state_dict(self.net.state_dict())
