"""Utils for saving and loading TD(lambda) agent checkpoints.

Writes ``weights.npy`` plus a ``meta.json`` sidecar (episode, depth, alpha,
lambda, gamma, seed, feature schema id, feature dim, weight norm). Loads
reject schema or dimension mismatches so an old checkpoint cannot silently
pair with a changed feature vector.

Used at training milestones and for frozen agents in later matches
(milestone-vs-milestone or human-vs-bot). This format is TD-specific; other
architectures should use their own checkpoint module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_agents.td.features import FEATURE_DIM, FEATURE_SCHEMA_ID
from rl_agents.td.linear_value import LinearValueFunction


def save_checkpoint(
    directory: Path | str,
    *,
    value_func: LinearValueFunction,
    episode: int,
    depth: int,
    alpha: float,
    lambda_: float,
    gamma: float,
    seed: int,
) -> Path:
    """Write ``weights.npy`` and ``meta.json``. Returns the checkpoint directory.

    directory: folder to create or overwrite.
    value_func: linear value function whose weights are saved.
    episode: training episode this snapshot belongs to.
    depth: alpha-beta depth to restore with the agent.
    alpha: TD step size, saved so learning can resume.
    lambda_: eligibility-trace decay, saved with the checkpoint.
    gamma: discount, saved with the checkpoint.
    seed: RNG seed of the training run.
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    weights_path = path / "weights.npy"
    meta_path = path / "meta.json"

    tmp_weights = path / "weights.npy.tmp"
    tmp_meta = path / "meta.json.tmp"
    with tmp_weights.open("wb") as handle:
        np.save(handle, value_func.w)
    meta: dict[str, Any] = {
        "episode": episode,
        "depth": depth,
        "alpha": alpha,
        "lambda": lambda_,
        "gamma": gamma,
        "seed": seed,
        "feature_schema_id": value_func.feature_schema_id,
        "feature_dim": int(value_func.w.shape[0]),
        "weight_norm": float(np.linalg.norm(value_func.w)),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_weights.replace(weights_path)
    tmp_meta.replace(meta_path)
    return path


def load_checkpoint(
    directory: Path | str,
) -> tuple[LinearValueFunction, dict[str, Any]]:
    """Load weights and metadata. Raises if the checkpoint does not match this code.

    directory: folder containing ``weights.npy`` and ``meta.json``.
    Returns ``(LinearValueFunction, meta)``, where ``meta`` is the saved JSON object.
    A missing file, a different feature schema, or a different feature length raises.
    """
    path = Path(directory)
    weights_path = path / "weights.npy"
    meta_path = path / "meta.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"checkpoint incomplete: {path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = meta.get("feature_schema_id")
    dim = meta.get("feature_dim")
    if schema != FEATURE_SCHEMA_ID:
        # prevent models from being loaded with the wrong feature schema...
        raise ValueError(
            f"feature schema mismatch: checkpoint={schema!r} code={FEATURE_SCHEMA_ID!r}"
        )
    if dim != FEATURE_DIM:
        raise ValueError(
            f"feature dim mismatch: checkpoint={dim!r} code={FEATURE_DIM!r}"
        )

    weights = np.load(weights_path)
    value_func = LinearValueFunction(weights)
    value_func.assert_finite()
    return value_func, meta


def build_checkpoint_path(root: Path, episode: int) -> Path:
    """Return ``root/episode_{episode}``.

    root: checkpoint directory from the training config.
    episode: episode number used in the folder name.
    """
    return root / f"episode_{episode}"
