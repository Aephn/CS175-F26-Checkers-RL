"""Optional subprocess adapter for the Raven Checkers alpha-beta bot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TextIO

from checkers.board import BLACK, WHITE, _validate_board
from checkers.moves import Move, legal_moves

PINNED_RAVEN_COMMIT = "92d5dbe27144ca7603fa5d3a3880df9186f39a1c"


class RavenUnavailableError(RuntimeError):
    """Raised when a usable Raven checkout cannot be found."""


class RavenProtocolError(RuntimeError):
    """Raised when the Raven worker fails or returns malformed data."""


def _default_raven_path() -> Path:
    # This file lives in src/checkers/, so the repo root is parents[2].
    return Path(__file__).resolve().parents[2] / "external" / "raven-checkers"


def _resolve_raven_path(path: str | Path | None) -> Path:
    value = path or os.environ.get("RAVEN_CHECKERS_PATH") or _default_raven_path()
    root = Path(value).expanduser().resolve()
    required = (root / "game" / "checkers.py", root / "ai" / "games.py")
    if not root.is_dir() or not all(file.is_file() for file in required):
        raise RavenUnavailableError(
            f"Raven checkout is unavailable at {root}. Run: "
            "git submodule update --init --recursive"
        )
    return root


class RavenAgent:
    """Callable Raven alpha-beta opponent with an isolated worker process."""

    def __init__(
        self,
        raven_path: str | Path | None = None,
        *,
        depth: int = 4,
        seed: int = 0,
    ) -> None:
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer from 0 through 2^32 - 1")
        self.raven_path = _resolve_raven_path(raven_path)
        worker = Path(__file__).resolve().parents[1] / "tools" / "raven_worker.py"
        self._process = subprocess.Popen(
            [
                sys.executable,
                str(worker),
                "--raven-path",
                str(self.raven_path),
                "--depth",
                str(depth),
                "--seed",
                str(seed),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self._process.stdin is None or self._process.stdout is None:
            self.close()
            raise RavenProtocolError("could not open Raven worker pipes")
        self._stdin: TextIO = self._process.stdin
        self._stdout: TextIO = self._process.stdout
        ready = self._read_response()
        if ready.get("protocol") != 1 or ready.get("ready") is not True:
            self.close()
            raise RavenProtocolError("Raven worker did not complete its handshake")
        self.version = str(ready.get("version", "unknown"))

    def _read_response(self) -> dict[str, object]:
        line = self._stdout.readline()
        if not line:
            detail = ""
            if self._process.stderr is not None and self._process.poll() is not None:
                detail = self._process.stderr.read().strip()
            suffix = f": {detail}" if detail else ""
            raise RavenProtocolError(f"Raven worker exited unexpectedly{suffix}")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            raise RavenProtocolError("Raven worker returned invalid JSON") from error
        if not isinstance(response, dict):
            raise RavenProtocolError("Raven worker response must be an object")
        if "error" in response:
            raise RavenProtocolError(str(response["error"]))
        return response

    def _request(
        self, operation: str, board: list[int], player: int
    ) -> list[Move]:
        _validate_board(board)
        if type(player) is not int or player not in (BLACK, WHITE):
            raise ValueError("player must be +1 (Black) or -1 (White)")
        if self._process is None or self._process.poll() is not None:
            raise RavenProtocolError("Raven worker is not running")
        request = {"op": operation, "board": board, "player": player}
        try:
            self._stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self._stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise RavenProtocolError("could not send a request to Raven") from error
        response = self._read_response()
        raw_moves = response.get("moves")
        if not isinstance(raw_moves, list):
            raise RavenProtocolError("Raven worker response is missing moves")
        moves: list[Move] = []
        for raw_move in raw_moves:
            if (
                not isinstance(raw_move, list)
                or len(raw_move) < 2
                or any(type(square) is not int for square in raw_move)
            ):
                raise RavenProtocolError("Raven worker returned an invalid move")
            moves.append(tuple(raw_move))
        return moves

    def external_legal_moves(self, board: list[int], player: int) -> list[Move]:
        """Return Raven's complete legal move paths for cross-checking."""
        return self._request("legal_moves", board, player)

    def __call__(self, board: list[int], player: int) -> Move:
        moves = self._request("choose", board, player)
        if len(moves) != 1:
            raise RavenProtocolError("Raven worker must return exactly one chosen move")
        move = moves[0]
        if move not in legal_moves(board, player):
            raise RavenProtocolError(f"Raven returned an illegal engine move: {move}")
        return move

    def close(self) -> None:
        """Stop the worker process. Safe to call more than once."""
        process = getattr(self, "_process", None)
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        self._process = None

    def __enter__(self) -> RavenAgent:
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

