"""Save and load linear-value checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_agent.td.features import FEATURE_DIM, FEATURE_SCHEMA_ID
from rl_agent.td.linear_value import LinearValue


def save_checkpoint(
    directory: Path | str,
    *,
    value: LinearValue,
    episode: int,
    depth: int,
    alpha: float,
    lambda_: float,
    gamma: float,
    seed: int,
) -> Path:
    """Write weights and metadata. Returns the checkpoint directory."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    weights_path = path / "weights.npy"
    meta_path = path / "meta.json"

    tmp_weights = path / "weights.npy.tmp"
    tmp_meta = path / "meta.json.tmp"
    with tmp_weights.open("wb") as handle:
        np.save(handle, value.w)
    meta: dict[str, Any] = {
        "episode": episode,
        "depth": depth,
        "alpha": alpha,
        "lambda": lambda_,
        "gamma": gamma,
        "seed": seed,
        "feature_schema_id": value.feature_schema_id,
        "feature_dim": int(value.w.shape[0]),
        "weight_norm": float(np.linalg.norm(value.w)),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_weights.replace(weights_path)
    tmp_meta.replace(meta_path)
    return path


def load_checkpoint(directory: Path | str) -> tuple[LinearValue, dict[str, Any]]:
    """Load weights and metadata. Raises on schema or dimension mismatch."""
    path = Path(directory)
    weights_path = path / "weights.npy"
    meta_path = path / "meta.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"checkpoint incomplete: {path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = meta.get("feature_schema_id")
    dim = meta.get("feature_dim")
    if schema != FEATURE_SCHEMA_ID:
        raise ValueError(
            f"feature schema mismatch: checkpoint={schema!r} code={FEATURE_SCHEMA_ID!r}"
        )
    if dim != FEATURE_DIM:
        raise ValueError(
            f"feature dim mismatch: checkpoint={dim!r} code={FEATURE_DIM!r}"
        )

    weights = np.load(weights_path)
    value = LinearValue(weights)
    value.assert_finite()
    return value, meta
