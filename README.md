# CS175 Checkers Engine

A deterministic American checkers engine for RL self-play and evaluation. It
provides immutable board operations, complete legal moves, game rules, the
official 156-opening deck, alpha-beta search, and an agent-facing game loop.

The learning system is intentionally separate from this repository layer. See
[ENGINE_CONTRACT.md](ENGINE_CONTRACT.md) for the exact RL-facing conventions.

## Requirements

- Python 3.10+
- Installable Python deps via `pip install -e ./rl` (NumPy, PyTorch, Matplotlib, Pillow)
- `ffmpeg` on `PATH` only if you record `.mp4` demos from the visual board

Run commands from the repository root. To verify the engine:

```bash
python3 -m unittest discover -v
```

## Quick start

```python
import random

from checkers.board import format_board, initial_board
from checkers.game import play_game
from checkers.moves import legal_moves
from checkers.openings import random_opening


def first_legal(board, player):
    return legal_moves(board, player)[0]


board = initial_board()
print(format_board(board))

opening = random_opening(random.Random(42))
result = play_game(first_legal, first_legal, opening=opening)
print(result["winner"], result["plies"])
```

An agent is any callable with this interface:

```python
def agent(board: list[int], player: int) -> tuple[int, ...]:
    return legal_moves(board, player)[0]
```

The engine passes agents an isolated board copy and rejects illegal returned
moves. `player` is `+1` for Black and `-1` for White.

## RL integration

```python
from checkers.board import encode

player = 1  # Black to move
state_vector = encode(board)  # np.int8, shape (32,)
rl_state = (state_vector, player)
```

The player must remain part of the RL state because `encode` contains only the
pieces. Search evaluators are Black-relative: positive values favor Black and
negative values favor White.

```python
from checkers.search import alpha_beta, material_evaluate

move = alpha_beta(board, player, depth=4, evaluate=material_evaluate)
```

## Public modules

- `checkers.board`: initialization, coordinates, encoding, and ASCII display
- `checkers.moves`: legal moves, full multi-jumps, captures, and move application
- `checkers.rules`: wins, repetition, no-capture clock, and ply cap
- `checkers.openings`: the official 156 three-move openings
- `checkers.search`: deterministic alpha-beta and material evaluation
- `checkers.game`: agent loop and complete game records
- `checkers.visualize`: standalone SVG snapshots and interactive HTML replays
- `checkers.evaluation`: paired-opening evaluation for any agent factories
- `checkers.openspiel`: optional random and MCTS evaluation opponents
- `checkers.raven`: optional Raven alpha-beta opponent in an isolated process

`play_game` returns:

```python
{
    "winner": 1,       # +1 Black, -1 White, 0 draw
    "plies": 73,
    "moves": [...],
    "boards": [...],  # initial board, then one snapshot per move
}
```

## Tests

Run a specific area with:

```bash
python3 -m unittest tests.test_moves -v
python3 -m unittest tests.test_rules -v
python3 -m unittest tests.test_search -v
python3 -m unittest tests.test_game -v
python3 -m unittest tests.test_perft -v
python3 -m unittest tests.test_visualize -v
python3 -m unittest tests.test_evaluation -v
python3 -m unittest tests.test_raven -v
```

Start-position perft regression counts are `7`, `49`, `302`, and `1469` for
depths 1 through 4.

The optional Phase 3.5 comparison requires the development-only `open_spiel`
package and does not affect runtime dependencies:

```bash
python3 tools/crosscheck_openspiel.py --games 100 --seed 0
```

Evaluate the built-in alpha-beta baseline against OpenSpiel. Each selected
opening is played twice with colors swapped:

```bash
python3 -m pip install open_spiel
python3 tools/evaluate_openspiel.py --bot mcts --simulations 500 \
  --openings 156 --json artifacts/openspiel-results.json
```

RL code can pass a fresh candidate agent for each game to
`checkers.evaluation.paired_opening_gauntlet`; this keeps evaluation state out
of the normal `play_game` contract. OpenSpiel declares a draw after 40
captureless plies, while this engine uses 80; those early external draws are
reported separately as `adjudicated_draws` in the summary.

```python
from checkers.evaluation import paired_opening_gauntlet
from checkers.openings import OPENINGS
from checkers.openspiel import OpenSpielAgent

summary = paired_opening_gauntlet(
    lambda game_index: make_rl_agent(),
    lambda game_index: OpenSpielAgent("mcts", seed=game_index),
    OPENINGS,
)
```

### Raven opponent

Raven is pinned as a Git submodule. Initialize it, then cross-check its rules:

```bash
git submodule update --init --recursive
python3 tools/crosscheck_raven.py --games 100 --seed 0
```

New clones can use `git clone --recurse-submodules ...` instead. Set
`RAVEN_CHECKERS_PATH` only to override the pinned checkout.

Run a paired-opening evaluation against Raven's headless alpha-beta search:

```bash
python3 tools/evaluate_raven.py --raven-depth 4 --openings 156 \
  --json artifacts/raven-results.json
```

Raven runs in a persistent subprocess and returns only move paths. This engine
still validates every move and remains responsible for all terminal rules.

The checked-in depth-2 reference run covers all 156 openings with colors
swapped (`312` games, seed `0`). The material alpha-beta baseline scored `26.4%`
against Raven: `2` wins, `161` draws, and `149` losses. Its machine-readable
summary is in `artifacts/raven-baseline-depth2.json`.

## Play and record a demo

Play in the terminal as Black against depth-2 search:

```bash
python3 tools/demo_board.py --black human --white search --depth 2
```

Generate a deterministic, headless engine-vs-engine replay plus an SVG slide
snapshot:

```bash
python3 tools/demo_board.py --opening random --seed 7 \
  --record artifacts/checkers-demo.html \
  --snapshot artifacts/checkers-final.svg
```

The HTML file is self-contained and supports play/pause, stepping, scrubbing,
speeds from 0.5× to 5×, board flipping, and `?autoplay=1` for recording a
presentation.

