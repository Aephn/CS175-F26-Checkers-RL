"""Shared checkpoint plumbing: atomic writes and metadata validation.

Each architecture keeps its own ``save_checkpoint`` / ``load_checkpoint`` (they
know their weights format, metadata fields, and schema constants) but builds
them from these helpers so every checkpoint is laid out the same way:

    <root>/episode_<n>/<weights file> + meta.json

Writes go through ``.tmp`` files and an atomic ``replace`` so a crash cannot
leave a half-written checkpoint. Loads reject metadata that does not match the
running code so an old checkpoint cannot silently pair with a changed encoding.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable
from typing import Any

META_NAME = "meta.json"


def build_checkpoint_path(root: Path, episode: int) -> Path:
    """Return ``root/episode_{episode}``.

    root: checkpoint directory from the training config.
    episode: episode number used in the folder name.
    """
    return root / f"episode_{episode}"


def write_checkpoint(
    directory: Path | str,
    *,
    weights_name: str,
    write_weights: Callable[[Path], None],
    meta: dict[str, Any],
) -> Path:
    """Write the weights file and ``meta.json`` atomically. Returns the folder.

    directory: folder to create or overwrite.
    weights_name: file name for the weights, such as ``weights.npy``.
    write_weights: callback that writes the weights to the (temporary) path it
        is given. It must write to exactly that path.
    meta: JSON-serializable metadata saved next to the weights.
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    weights_path = path / weights_name
    meta_path = path / META_NAME

    tmp_weights = path / f"{weights_name}.tmp"
    tmp_meta = path / f"{META_NAME}.tmp"
    write_weights(tmp_weights)
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_weights.replace(weights_path)
    tmp_meta.replace(meta_path)
    return path


def read_checkpoint(
    directory: Path | str, *, weights_name: str
) -> tuple[Path, dict[str, Any]]:
    """Return ``(weights_path, meta)`` for a checkpoint folder.

    directory: folder containing the weights file and ``meta.json``.
    weights_name: file name of the weights, such as ``weights.npy``.
    Raises ``FileNotFoundError`` if either file is missing.
    """
    path = Path(directory)
    weights_path = path / weights_name
    meta_path = path / META_NAME
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"checkpoint incomplete: {path}")
    return weights_path, json.loads(meta_path.read_text(encoding="utf-8"))


def check_meta(meta: dict[str, Any], **expected: Any) -> None:
    """Raise ``ValueError`` if any ``meta[key]`` differs from the expected value.

    meta: metadata loaded from ``meta.json``.
    expected: keys and the values the running code requires, such as
        ``encoding_schema_id=ENCODING_SCHEMA_ID``.
    """
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"{key} mismatch: checkpoint={meta.get(key)!r} code={value!r}"
            )
