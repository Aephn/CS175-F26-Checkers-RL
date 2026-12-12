"""Rudimentary tkinter board for interactive checkers play."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import tkinter as tk
from pathlib import Path
from collections.abc import Callable

from checkers.board import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    WHITE_KING,
    rc_to_square,
    square_to_rc,
)
from checkers.moves import Move, captured_squares, legal_moves

_CELL = 64
_MARGIN = 28
_BOARD_PX = _CELL * 8
_LIGHT = "#e8d5b5"
_DARK = "#7a4e2d"
_SELECT = "#f0c040"
_TARGET = "#6cb37a"
_MOVABLE = "#4a90d9"
_FORCED = "#d94a4a"
_BLACK_FILL = "#1c1c1c"
_WHITE_FILL = "#f4f0e6"
_BLACK_OUTLINE = "#000000"
_WHITE_OUTLINE = "#8a8070"
_DEFAULT_FRAME_MS = 500
_FINAL_FRAME_MS = 1500


class VisualBoard:
    """Click-to-move / spectator checkers window."""

    def __init__(
        self,
        title: str = "Checkers",
        *,
        record_path: str | Path | None = None,
        frame_ms: int = _DEFAULT_FRAME_MS,
    ) -> None:
        self.root = tk.Tk()
        self.root.title(title)
        self.root.resizable(False, False)

        self.status = tk.StringVar(value="Starting…")
        self._move_ready = tk.BooleanVar(value=False)
        self._pause_done = tk.BooleanVar(value=False)
        tk.Label(
            self.root,
            textvariable=self.status,
            font=("Helvetica", 14),
            pady=8,
        ).pack()

        size = _BOARD_PX + 2 * _MARGIN
        self.canvas = tk.Canvas(self.root, width=size, height=size, highlightthickness=0)
        self.canvas.pack(padx=8, pady=(0, 8))
        self.canvas.bind("<Button-1>", self._on_click)

        self._board: list[int] = [0] * 32
        self._player = BLACK
        self._moves: list[Move] = []
        self._movable: set[int] = set()
        self._forced_capture = False
        self._selected: int | None = None
        self._targets: dict[int, list[Move]] = {}
        self._chosen: Move | None = None
        self._waiting = False
        self._closed = False

        self._record_path = Path(record_path) if record_path is not None else None
        self._frame_ms = max(40, int(frame_ms))
        self._frames: list[object] = []
        self._durations_ms: list[int] = []
        self._recording_saved = False

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._draw_static_grid()
        if self._record_path is not None:
            # Ensure geometry is realized before the first grab.
            self.root.update_idletasks()
            self.root.update()
    def ask_move(self, board: list[int], player: int) -> Move:
        """Block until the human picks a legal move, then return it."""
        if self._closed:
            raise RuntimeError("window closed")

        self._board = list(board)
        self._player = player
        self._moves = legal_moves(board, player)
        self._movable = {move[0] for move in self._moves}
        self._forced_capture = bool(self._moves) and bool(
            captured_squares(self._moves[0])
        )
        self._selected = None
        self._targets = {}
        self._chosen = None
        self._waiting = True
        self._move_ready.set(False)

        side = "Black" if player == BLACK else "White"
        if self._forced_capture:
            self.status.set(
                f"{side}: capture required — click a red-highlighted piece"
            )
        else:
            self.status.set(
                f"{side} to move — click a blue-highlighted piece, then a destination"
            )
        self._redraw()
        self._capture_frame()
        self.root.wait_variable(self._move_ready)

        if self._closed or self._chosen is None:
            raise RuntimeError("window closed before a move was chosen")
        self._waiting = False
        return self._chosen

    def show_position(self, board: list[int], message: str) -> None:
        """Update the board without waiting for input (e.g. bot thinking)."""
        if self._closed:
            return
        self._board = list(board)
        self._movable = set()
        self._forced_capture = False
        self._selected = None
        self._targets = {}
        self._waiting = False
        self.status.set(message)
        self._redraw()
        self.root.update()
        self._capture_frame()

    def show_result(
        self, winner: int, plies: int, *, message: str | None = None
    ) -> None:
        """Show the final position and wait until the window is closed."""
        if self._closed:
            return
        if message is None:
            label = {1: "Black wins", -1: "White wins", 0: "Draw"}[winner]
            message = f"{label} after {plies} plies"
        self.status.set(f"{message} — close the window to exit")
        self._movable = set()
        self._forced_capture = False
        self._selected = None
        self._targets = {}
        self._waiting = False
        self._redraw()
        self.root.update()
        self._capture_frame(duration_ms=_FINAL_FRAME_MS)
        path = self.save_recording()
        if path is not None:
            self.status.set(f"{message} — saved {path.name}; close the window to exit")
            self.root.update()
        self.root.mainloop()

    def pause(self, ms: int) -> None:
        """Block briefly while keeping the UI responsive."""
        if self._closed or ms <= 0:
            return
        if self._durations_ms:
            self._durations_ms[-1] = max(self._durations_ms[-1], int(ms))
        self._pause_done.set(False)
        self.root.after(ms, lambda: self._pause_done.set(True))
        self.root.wait_variable(self._pause_done)

    def wrap_bot(
        self,
        bot: Callable[[list[int], int], Move],
        *,
        name: str = "bot",
        delay_ms: int = 0,
    ) -> Callable[[list[int], int], Move]:
        """Wrap a bot so the UI shows labels (and optional think delay) each turn."""

        def wrapped(board: list[int], player: int) -> Move:
            if self._closed:
                raise RuntimeError("window closed")
            side = "Black" if player == BLACK else "White"
            self.show_position(board, f"{side} ({name}) to move")
            self.pause(delay_ms)
            if self._closed:
                raise RuntimeError("window closed")
            self.show_position(board, f"{side} ({name}) thinking…")
            return bot(board, player)

        return wrapped

    def save_recording(self) -> Path | None:
        """Encode captured frames to ``record_path`` (``.gif`` or ``.mp4``)."""
        if self._record_path is None or self._recording_saved or not self._frames:
            return None

        destination = self._record_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        suffix = destination.suffix.lower()
        if suffix == ".mp4":
            self._write_mp4(destination)
        else:
            if suffix != ".gif":
                destination = destination.with_suffix(".gif")
            self._write_gif(destination)

        self._recording_saved = True
        self._record_path = destination
        return destination

    def _capture_frame(self, duration_ms: int | None = None) -> None:
        if self._record_path is None or self._closed:
            return
        try:
            from PIL import ImageGrab
        except ImportError as exc:
            raise RuntimeError(
                "Recording requires Pillow (`pip install pillow`)."
            ) from exc

        self.root.update_idletasks()
        self.root.update()
        x = self.root.winfo_rootx()
        y = self.root.winfo_rooty()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        if w <= 1 or h <= 1:
            return
        frame = ImageGrab.grab(bbox=(x, y, x + w, y + h)).convert("RGB")
        self._frames.append(frame)
        self._durations_ms.append(
            self._frame_ms if duration_ms is None else max(40, int(duration_ms))
        )

    def _write_gif(self, path: Path) -> None:
        first, *rest = self._frames
        first.save(
            path,
            save_all=True,
            append_images=rest,
            duration=self._durations_ms,
            loop=0,
        )

    def _write_mp4(self, path: Path) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                "Recording .mp4 requires ffmpeg on PATH (or use a .gif path)."
            )
        # Constant fps from the default frame duration; pause stretches use
        # duplicated stills so ffmpeg can use a fixed rate.
        fps = max(1.0, 1000.0 / self._frame_ms)
        with tempfile.TemporaryDirectory(prefix="checkers-frames-") as tmp:
            tmp_dir = Path(tmp)
            index = 0
            for frame, duration in zip(self._frames, self._durations_ms):
                copies = max(1, round(duration / self._frame_ms))
                for _ in range(copies):
                    frame.save(tmp_dir / f"frame_{index:05d}.png")
                    index += 1
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                f"{fps:.4f}",
                "-i",
                str(tmp_dir / "frame_%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ]
            subprocess.run(cmd, check=True)

    def _on_close(self) -> None:
        self._closed = True
        self._chosen = None
        self._move_ready.set(True)
        self._pause_done.set(True)
        try:
            self.save_recording()
        except Exception:
            pass
        self.root.destroy()
    def _draw_static_grid(self) -> None:
        for row in range(8):
            for col in range(8):
                x0 = _MARGIN + col * _CELL
                y0 = _MARGIN + row * _CELL
                color = _DARK if (row + col) % 2 else _LIGHT
                self.canvas.create_rectangle(
                    x0, y0, x0 + _CELL, y0 + _CELL, fill=color, outline=color, tags="sq"
                )
        for i in range(8):
            self.canvas.create_text(
                _MARGIN + i * _CELL + _CELL / 2,
                _MARGIN / 2,
                text=str(i),
                font=("Helvetica", 11),
                tags="label",
            )
            self.canvas.create_text(
                _MARGIN / 2,
                _MARGIN + i * _CELL + _CELL / 2,
                text=str(i),
                font=("Helvetica", 11),
                tags="label",
            )

    def _redraw(self) -> None:
        self.canvas.delete("piece")
        self.canvas.delete("hl")

        if self._waiting and self._selected is None:
            outline = _FORCED if self._forced_capture else _MOVABLE
            for sq in self._movable:
                self._paint_square(sq, outline)

        if self._selected is not None:
            self._paint_square(self._selected, _SELECT)
            for target in self._targets:
                self._paint_square(target, _TARGET)

        for sq, piece in enumerate(self._board):
            if piece == 0:
                continue
            row, col = square_to_rc(sq)
            cx = _MARGIN + col * _CELL + _CELL / 2
            cy = _MARGIN + row * _CELL + _CELL / 2
            r = _CELL * 0.36
            if piece in (BLACK_MAN, BLACK_KING):
                fill, outline = _BLACK_FILL, _BLACK_OUTLINE
            else:
                fill, outline = _WHITE_FILL, _WHITE_OUTLINE
            self.canvas.create_oval(
                cx - r,
                cy - r,
                cx + r,
                cy + r,
                fill=fill,
                outline=outline,
                width=2,
                tags="piece",
            )
            if piece in (BLACK_KING, WHITE_KING):
                crown = "★" if piece == BLACK_KING else "☆"
                self.canvas.create_text(
                    cx,
                    cy,
                    text=crown,
                    fill="#f0c040" if piece == BLACK_KING else "#5a5040",
                    font=("Helvetica", 18, "bold"),
                    tags="piece",
                )

    def _paint_square(self, sq: int, color: str) -> None:
        row, col = square_to_rc(sq)
        x0 = _MARGIN + col * _CELL
        y0 = _MARGIN + row * _CELL
        pad = 3
        self.canvas.create_rectangle(
            x0 + pad,
            y0 + pad,
            x0 + _CELL - pad,
            y0 + _CELL - pad,
            outline=color,
            width=3,
            tags="hl",
        )

    def _on_click(self, event: tk.Event) -> None:
        if not self._waiting or self._closed:
            return
        col = (event.x - _MARGIN) // _CELL
        row = (event.y - _MARGIN) // _CELL
        if not (0 <= row < 8 and 0 <= col < 8):
            return
        sq = rc_to_square(int(row), int(col))
        if sq is None:
            return

        if self._selected is not None and sq in self._targets:
            # Prefer the first legal path that ends on the clicked square.
            self._chosen = self._targets[sq][0]
            self._waiting = False
            self.status.set("Move played")
            self._move_ready.set(True)
            return

        # Select / reselect a piece that has at least one legal move.
        candidates = [m for m in self._moves if m[0] == sq]
        if not candidates:
            if self._forced_capture:
                self.status.set(
                    "Capture is mandatory — only red-highlighted pieces can move"
                )
            elif self._movable:
                self.status.set(
                    "That piece has no legal move — click a blue-highlighted piece"
                )
            return
        self._selected = sq
        self._targets = {}
        for move in candidates:
            self._targets.setdefault(move[-1], []).append(move)
        side = "Black" if self._player == BLACK else "White"
        if self._forced_capture:
            self.status.set(f"{side}: capturing — click a green landing square")
        else:
            self.status.set(f"{side}: selected — click a green destination")
        self._redraw()
