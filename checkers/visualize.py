"""Dependency-free SVG snapshots and self-contained HTML game replays."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import cast

from checkers.board import _validate_board, square_to_rc
from checkers.moves import Move

_LIGHT = "#ead7b7"
_DARK = "#527a5b"
_BLACK = "#17201b"
_WHITE = "#f5efe2"
_GOLD = "#f2b84b"


def _display_rc(square: int, flipped: bool) -> tuple[int, int]:
    row, col = square_to_rc(square)
    return (7 - row, 7 - col) if flipped else (row, col)


def board_to_svg(
    board: list[int], move: Move | None = None, *, flipped: bool = False
) -> str:
    """Render a board as a standalone, slide-friendly SVG string."""
    _validate_board(board)
    if move is not None:
        if not isinstance(move, tuple) or len(move) < 2:
            raise ValueError("move must be a path tuple with at least two squares")
        for square in move:
            square_to_rc(square)

    origin = 40
    cell = 80
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 720" '
        'role="img" aria-label="American checkers board">',
        '<rect width="720" height="720" rx="20" fill="#24352a"/>',
    ]

    for display_row in range(8):
        for display_col in range(8):
            board_row = 7 - display_row if flipped else display_row
            board_col = 7 - display_col if flipped else display_col
            color = _DARK if (board_row + board_col) % 2 == 1 else _LIGHT
            elements.append(
                f'<rect x="{origin + display_col * cell}" '
                f'y="{origin + display_row * cell}" width="{cell}" height="{cell}" '
                f'fill="{color}"/>'
            )

    if move is not None:
        points = []
        for square in move:
            row, col = _display_rc(square, flipped)
            points.append(f"{origin + col * cell + cell / 2},{origin + row * cell + cell / 2}")
        elements.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{_GOLD}" '
            'stroke-width="10" stroke-linecap="round" stroke-linejoin="round" '
            'opacity="0.9"/>'
        )

    for square, piece in enumerate(board):
        if piece == 0:
            continue
        row, col = _display_rc(square, flipped)
        cx = origin + col * cell + cell / 2
        cy = origin + row * cell + cell / 2
        fill = _BLACK if piece > 0 else _WHITE
        stroke = "#f4f0e8" if piece > 0 else "#6b5f4e"
        elements.append(
            f'<circle cx="{cx}" cy="{cy}" r="29" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="4"/>'
        )
        elements.append(
            f'<circle cx="{cx}" cy="{cy - 3}" r="20" fill="none" '
            f'stroke="{stroke}" stroke-width="2" opacity="0.55"/>'
        )
        if abs(piece) == 2:
            crown_fill = _GOLD if piece > 0 else "#9b6a16"
            elements.append(
                f'<text x="{cx}" y="{cy + 9}" text-anchor="middle" '
                f'font-family="system-ui,sans-serif" font-size="27" font-weight="700" '
                f'fill="{crown_fill}">K</text>'
            )

    files = "abcdefgh"
    for index in range(8):
        file_label = files[7 - index] if flipped else files[index]
        rank_label = str(index + 1) if flipped else str(8 - index)
        elements.append(
            f'<text x="{origin + index * cell + cell / 2}" y="704" '
            f'text-anchor="middle" fill="#f4f0e8" font-family="system-ui,sans-serif" '
            f'font-size="18">{file_label}</text>'
        )
        elements.append(
            f'<text x="16" y="{origin + index * cell + cell / 2 + 6}" '
            f'text-anchor="middle" fill="#f4f0e8" font-family="system-ui,sans-serif" '
            f'font-size="18">{rank_label}</text>'
        )

    elements.append("</svg>")
    return "\n".join(elements)


def write_board_svg(
    board: list[int], path: str | Path, move: Move | None = None, *, flipped: bool = False
) -> Path:
    """Write a standalone SVG snapshot and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        board_to_svg(board, move, flipped=flipped), encoding="utf-8"
    )
    return destination


def _record_data(
    result: dict[str, object],
) -> tuple[int, int, list[Move], list[list[int]]]:
    try:
        winner = result["winner"]
        plies = result["plies"]
        moves = result["moves"]
        boards = result["boards"]
    except (KeyError, TypeError) as error:
        raise ValueError("result is missing required game record fields") from error

    if type(winner) is not int or winner not in (-1, 0, 1):
        raise ValueError("result winner must be -1, 0, or 1")
    if type(plies) is not int or plies < 0:
        raise ValueError("result plies must be a non-negative integer")
    if not isinstance(moves, list) or not isinstance(boards, list):
        raise ValueError("result moves and boards must be lists")
    if len(moves) != plies or len(boards) != plies + 1:
        raise ValueError("result record lengths are inconsistent")
    for board in boards:
        _validate_board(board)
    for move in moves:
        if not isinstance(move, tuple) or len(move) < 2:
            raise ValueError("result contains an invalid move")
        for square in move:
            square_to_rc(square)
    return winner, plies, cast(list[Move], moves), cast(list[list[int]], boards)


def replay_to_html(
    result: dict[str, object], *, title: str = "Checkers replay", interval_ms: int = 900
) -> str:
    """Return a self-contained interactive HTML replay for a game record."""
    winner, plies, moves, boards = _record_data(result)
    if type(interval_ms) is not int or interval_ms < 100:
        raise ValueError("interval_ms must be an integer of at least 100")

    payload = json.dumps(
        {"winner": winner, "plies": plies, "moves": moves, "boards": boards},
        separators=(",", ":"),
    ).replace("</", "<\\/")
    safe_title = html.escape(title)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{ color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; min-height: 100vh; display: grid; place-items: center; color: #f7f3e8;
  background: radial-gradient(circle at top, #365844 0, #17261d 58%, #0e1712 100%); }}
.shell {{ width: min(94vw, 820px); padding: 28px; }}
.title-row {{ display: flex; justify-content: space-between; gap: 18px; align-items: end; margin-bottom: 16px; }}
h1 {{ font-size: clamp(22px, 4vw, 36px); font-weight: 650; margin: 0; letter-spacing: -0.025em; }}
.status {{ color: #c7d5ca; font-variant-numeric: tabular-nums; text-align: right; }}
.board-wrap {{ position: relative; width: 100%; aspect-ratio: 1; border-radius: 20px; overflow: hidden;
  box-shadow: 0 28px 70px rgba(0,0,0,.42); }}
svg {{ display: block; width: 100%; height: 100%; }}
.controls {{ display: grid; grid-template-columns: auto auto auto 1fr auto; gap: 10px; align-items: center; margin-top: 18px; }}
button, select {{ appearance: none; border: 1px solid rgba(255,255,255,.18); border-radius: 10px; color: #f7f3e8;
  background: rgba(255,255,255,.09); padding: 10px 14px; font: inherit; }}
button:hover {{ background: rgba(255,255,255,.16); }}
button:focus-visible, select:focus-visible, input:focus-visible {{ outline: 3px solid #f2b84b; outline-offset: 2px; }}
input[type=range] {{ width: 100%; accent-color: #f2b84b; }}
.move {{ margin-top: 12px; min-height: 1.5em; color: #d9e1db; text-align: center; font-variant-numeric: tabular-nums; }}
@media (max-width: 620px) {{ .shell {{ padding: 14px; }} .controls {{ grid-template-columns: repeat(3, auto); }}
  .controls input {{ grid-column: 1 / -1; grid-row: 2; }} .controls select {{ grid-column: 1 / -1; }} }}
</style>
</head>
<body>
<main class="shell">
  <div class="title-row"><h1>{safe_title}</h1><div class="status" id="status" aria-live="polite"></div></div>
  <div class="board-wrap" id="board" aria-label="Checkers board"></div>
  <div class="controls">
    <button id="prev" type="button" aria-label="Previous move">◀</button>
    <button id="play" type="button">Play</button>
    <button id="next" type="button" aria-label="Next move">▶</button>
    <input id="timeline" type="range" min="0" max="{plies}" value="0" aria-label="Replay position">
    <select id="speed" aria-label="Playback speed">
      <option value="0.5">0.5×</option><option value="1" selected>1×</option>
      <option value="1.5">1.5×</option><option value="2">2×</option>
      <option value="3">3×</option><option value="4">4×</option><option value="5">5×</option>
    </select>
    <button id="flip" type="button">Flip board</button>
  </div>
  <div class="move" id="move"></div>
</main>
<script>
const game = {payload};
const baseInterval = {interval_ms};
const colors = {{ light:'#ead7b7', dark:'#527a5b', black:'#17201b', white:'#f5efe2', gold:'#f2b84b' }};
let ply = 0, flipped = false, timer = null;
const boardEl = document.getElementById('board');
const statusEl = document.getElementById('status');
const moveEl = document.getElementById('move');
const timeline = document.getElementById('timeline');
const playButton = document.getElementById('play');
const speed = document.getElementById('speed');
function rc(sq) {{ const r=Math.floor(sq/4), o=sq%4; return [r,2*o+(r%2===0?1:0)]; }}
function xy(sq) {{ let [r,c]=rc(sq); if(flipped){{r=7-r;c=7-c;}} return [c*100+50,r*100+50]; }}
function render() {{
  const board=game.boards[ply], last=ply?game.moves[ply-1]:null; let svg='<svg viewBox="0 0 800 800" role="img" aria-label="Checkers position">';
  for(let r=0;r<8;r++) for(let c=0;c<8;c++) {{ const br=flipped?7-r:r, bc=flipped?7-c:c;
    svg+=`<rect x="${{c*100}}" y="${{r*100}}" width="100" height="100" fill="${{(br+bc)%2?colors.dark:colors.light}}"/>`; }}
  if(last) {{ const pts=last.map(s=>xy(s).join(',')).join(' '); svg+=`<polyline points="${{pts}}" fill="none" stroke="${{colors.gold}}" stroke-width="12" stroke-linecap="round" stroke-linejoin="round" opacity=".9"/>`; }}
  board.forEach((piece,sq)=>{{ if(!piece)return; const [x,y]=xy(sq), fill=piece>0?colors.black:colors.white, stroke=piece>0?'#f4f0e8':'#6b5f4e';
    svg+=`<circle cx="${{x}}" cy="${{y}}" r="36" fill="${{fill}}" stroke="${{stroke}}" stroke-width="5"/>`;
    svg+=`<circle cx="${{x}}" cy="${{y-3}}" r="25" fill="none" stroke="${{stroke}}" stroke-width="3" opacity=".55"/>`;
    if(Math.abs(piece)===2) svg+=`<text x="${{x}}" y="${{y+11}}" text-anchor="middle" font-size="34" font-weight="700" fill="#f2b84b">K</text>`;
  }}); boardEl.innerHTML=svg+'</svg>';
  timeline.value=ply; statusEl.textContent=`Ply ${{ply}} / ${{game.plies}}`;
  const side=ply%2===0?'Black':'White';
  moveEl.textContent=last?`${{ply%2?'Black':'White'}}: ${{last.map(s=>s+1).join('–')}} · ${{side}} to move`:`Initial position · ${{side}} to move`;
}}
function stop() {{ if(timer)clearInterval(timer); timer=null; playButton.textContent='Play'; }}
function play() {{ if(timer){{stop();return;}} if(ply>=game.plies)ply=0; playButton.textContent='Pause';
  timer=setInterval(()=>{{ if(ply>=game.plies){{stop();return;}} ply++;render(); }},Math.max(40,baseInterval/Number(speed.value))); render(); }}
document.getElementById('prev').onclick=()=>{{stop();ply=Math.max(0,ply-1);render();}};
document.getElementById('next').onclick=()=>{{stop();ply=Math.min(game.plies,ply+1);render();}};
document.getElementById('flip').onclick=()=>{{flipped=!flipped;render();}};
timeline.oninput=()=>{{stop();ply=Number(timeline.value);render();}}; playButton.onclick=play; speed.onchange=()=>{{if(timer){{stop();play();}}}};
document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')document.getElementById('prev').click(); if(e.key==='ArrowRight')document.getElementById('next').click(); if(e.key===' '){{e.preventDefault();play();}}}});
render(); if(new URLSearchParams(location.search).get('autoplay')==='1')play();
</script>
</body>
</html>
"""


def write_replay_html(
    result: dict[str, object],
    path: str | Path,
    *,
    title: str = "Checkers replay",
    interval_ms: int = 900,
) -> Path:
    """Write a self-contained interactive replay and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        replay_to_html(result, title=title, interval_ms=interval_ms),
        encoding="utf-8",
    )
    return destination

