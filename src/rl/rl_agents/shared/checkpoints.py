"""Write and load ``episode_<n>`` checkpoints (weights file plus meta.json).

Writes go to a temp file, then ``replace``. Loads reject metadata that does
not match the running code.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable
from typing import Any

META_NAME = "meta.json"


def build_checkpoint_path(root: Path, episode: int) -> Path:
    """Return ``root/episode_{episode}``."""
    return root / f"episode_{episode}"


def write_checkpoint(
    directory: Path | str,
    *,
    weights_name: str,
    write_weights: Callable[[Path], None],
    meta: dict[str, Any],
) -> Path:
    """Write the weights file and ``meta.json``, then return the folder.

    ``write_weights`` must write to the temporary path it is given.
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
    """Return ``(weights_path, meta)`` for a checkpoint folder."""
    path = Path(directory)
    weights_path = path / weights_name
    meta_path = path / META_NAME
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"checkpoint incomplete: {path}")
    return weights_path, json.loads(meta_path.read_text(encoding="utf-8"))


def check_meta(meta: dict[str, Any], **expected: Any) -> None:
    """Raise ``ValueError`` if ``meta`` disagrees with the expected fields."""
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"{key} mismatch: checkpoint={meta.get(key)!r} code={value!r}"
            )
