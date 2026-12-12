"""Mover-relative board encoding, afterstate network, and DQN checkpoints.

Bump ``ENCODING_SCHEMA_ID`` when the encoding changes, or an old checkpoint
will load into the wrong input size. White is rotated 180 degrees (square
``i`` maps to ``31 - i``) and sign-flipped so both colors share one network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from checkers.board import BLACK, PLAYABLE_SQUARES, WHITE
from rl_agents.shared.checkpoints import (
    check_meta,
    read_checkpoint,
    write_checkpoint,
)

# NOTE: MAKE SURE TO UPDATE THIS WHEN THE ENCODING CHANGES!!!
ENCODING_SCHEMA_ID = "dqn_onehot_v1"
INPUT_DIM = 4 * PLAYABLE_SQUARES  # own man, own king, opponent man, opponent king
WEIGHTS_NAME = "model.pt"


def canonical_boards(boards, player: int) -> np.ndarray:
    """Return boards re-expressed from ``player``'s perspective as int8 arrays.

    boards: one engine board (32 ints) or a stack of boards with shape (..., 32).
    player: the side whose perspective to use. ``1`` is Black, ``-1`` is White.
    Always returns a new array; the input is never modified.
    """
    if player not in (BLACK, WHITE):
        raise ValueError("player must be +1 (Black) or -1 (White)")
    arr = np.array(boards, dtype=np.int8)
    if arr.shape[-1:] != (PLAYABLE_SQUARES,):
        raise ValueError("boards must have 32 squares on the last axis")
    if player == WHITE:
        arr = -arr[..., ::-1]
    return np.ascontiguousarray(arr)


def encode_canonical(canon: np.ndarray) -> np.ndarray:
    """One-hot encode canonical boards into float32 network inputs.

    canon: int8 array of shape (..., 32) from ``canonical_boards``.
    Returns shape (..., INPUT_DIM) with planes [own man, own king, opp man, opp king].
    """
    canon = np.asarray(canon)
    planes = (canon == 1, canon == 2, canon == -1, canon == -2)
    return np.concatenate(planes, axis=-1).astype(np.float32)


def encode(board: list[int], player: int) -> np.ndarray:
    """Encode one engine board from ``player``'s perspective (shape (INPUT_DIM,))."""
    return encode_canonical(canonical_boards(board, player))


class QNetwork(nn.Module):
    """MLP from an encoded afterstate to the mover's expected result."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_sizes: tuple[int, ...] = (256, 128),
    ) -> None:
        super().__init__()
        if not hidden_sizes or any(type(h) is not int or h < 1 for h in hidden_sizes):
            raise ValueError("hidden_sizes must be a non-empty tuple of positive ints")
        layers: list[nn.Module] = []
        width = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.ReLU())
            width = hidden
        layers.append(nn.Linear(width, 1))
        layers.append(nn.Tanh())
        self.input_dim = input_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return values with the last axis removed: (..., input_dim) -> (...)."""
        return self.layers(x).squeeze(-1)


def save_checkpoint(
    directory: Path | str,
    *,
    net: QNetwork,
    episode: int,
    gamma: float,
    lr: float,
    seed: int,
) -> Path:
    """Write ``model.pt`` and ``meta.json``. Returns the checkpoint directory."""
    meta: dict[str, Any] = {
        "episode": episode,
        "hidden_sizes": list(net.hidden_sizes),
        "gamma": gamma,
        "lr": lr,
        "seed": seed,
        "encoding_schema_id": ENCODING_SCHEMA_ID,
        "input_dim": net.input_dim,
    }
    return write_checkpoint(
        directory,
        weights_name=WEIGHTS_NAME,
        write_weights=lambda path: torch.save(net.state_dict(), path),
        meta=meta,
    )


def load_checkpoint(directory: Path | str) -> tuple[QNetwork, dict[str, Any]]:
    """Load a network and its metadata. Raises if the encoding does not match."""
    model_path, meta = read_checkpoint(directory, weights_name=WEIGHTS_NAME)
    check_meta(meta, encoding_schema_id=ENCODING_SCHEMA_ID, input_dim=INPUT_DIM)

    net = QNetwork(input_dim=meta["input_dim"], hidden_sizes=tuple(meta["hidden_sizes"]))
    net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    net.eval()
    return net, meta
