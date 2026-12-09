# Checkers Engine Contract

This document fixes the engine behavior consumed by the RL code. The public
signatures from the project prompt remain unchanged.

## 1. State and coordinates

- A board is a `list[int]` of length 32. Engine functions never mutate it.
- Pieces are `0` (empty), `1/2` (Black man/king), and `-1/-2` (White man/king).
- Black is `+1`, moves first, and moves toward increasing row numbers. White is
  `-1` and moves toward decreasing row numbers.
- Square `0` is `(0, 1)`. Dark squares are those where `(row + col) % 2 == 1`,
  indexed row-major.
- `initial_board()` places Black on rows 0-2 and White on rows 5-7.
- Invalid boards, players, coordinates, or moves raise `ValueError`.

`encode(board)` returns a new, deterministic NumPy array of shape `(32,)` and
dtype `np.int8`. It encodes the board only; an RL state must pair it with the
current `player`.

`format_board(board)` returns an ASCII rendering for logs and debugging. It has
no effect on the engine state or learning representation.

## 2. Moves

A move is the complete path `(start, landing, ...)`.

- Captures are mandatory across the whole board.
- A capturing piece must continue while another capture is available.
- A man that reaches its promotion row becomes a king and ends the turn
  immediately, including during a capture sequence.
- Men may capture only in their forward direction, matching American checkers.
- `legal_moves` returns a lexicographically sorted list for reproducibility.
- `apply_move` accepts only a currently legal move and returns a new board.
- `captured_squares` returns jump midpoints; it returns `[]` for a quiet move.

## 3. RL and search conventions

The injected `evaluate(board)` value is always from Black's perspective:

- positive: favorable to Black;
- negative: favorable to White;
- zero: neutral.

Alpha-beta maximizes for Black and minimizes for White. It is deterministic:
captures are ordered before quiet moves, existing order is preserved within
each group, and equal scores select the first move. Search has no game-history
parameter, so it detects decisive terminal nodes but not repetition or move-clock
draws. Calling it with `depth < 1` or a position with no legal move raises
`ValueError`.

A simple Black-relative `material_evaluate` is provided in `search.py` for tests;
the engine never imports learning code.

## 4. History and results

Engine history is a chronological `list` of board snapshots:

- it includes the initial board and the current board;
- every ply contributes exactly one new snapshot;
- position equality uses all 32 piece values;
- positions at an even distance from the current snapshot have the same player
  to move;
- a capture is detected by a decrease in total occupied squares.

This supports the required rules without adding metadata to the public API:

- three occurrences of the same board with the same player to move: draw;
- 80 consecutive plies without a capture: draw;
- 200 total plies: draw.

A win by elimination or blocking takes precedence if it occurs on the same ply
as a draw threshold. In `winner(board, player, history)`, `player` is the side
to move; the result is `+1`, `-1`, `0`, or `None`.

## 5. Openings and game records

- An opening is exactly three legal plies: Black, White, Black.
- `openings.py` contains all 156 official ACF three-move openings.
- `random_opening(rng)` uses only the supplied RNG and returns a copy.
- `apply_opening` validates and applies those three plies without mutation.
- `opening=None` means start normally with Black to move.

`play_game` passes a board copy to each agent, validates the returned move, and
never calls an agent in a terminal state. Its result has:

- `winner`: `+1`, `-1`, or `0`;
- `plies`: total moves played, including opening moves;
- `moves`: every move in chronological order;
- `boards`: the initial board followed by one snapshot after every move.

Thus `len(boards) == plies + 1` and `len(moves) == plies`. `max_plies` is a
non-negative additional game limit; the rules layer still enforces the absolute
200-ply cap. If an opening is supplied, `max_plies` must be at least three.

## 6. Module boundaries

- `board.py`: representation, coordinates, initialization, encoding.
- `moves.py`: generation, capture paths, legal application.
- `rules.py`: terminal results and history-based draws.
- `openings.py`: verified opening data and application.
- `search.py`: deterministic alpha-beta and test evaluator.
- `game.py`: agent loop, snapshots, limits, and result records.
- `visualize.py`: optional SVG snapshots and self-contained HTML replays.
- `evaluation.py`: paired-opening gauntlets using fresh agent factories.
- `openspiel.py`: optional random and MCTS opponents for evaluation only.
- `raven.py`: optional subprocess adapter for Raven alpha-beta evaluation.

Learning, training, feature extraction, evaluation plots, and RL policy logic
remain outside the engine.

## 7. Acceptance gates

Tests cover the published examples plus immutability, stable ordering, invalid
agent moves, callback isolation, history boundaries, record replay, and all 156
openings. Perft depths 1-4 are Phase 3 regression tests. Randomized OpenSpiel
comparison is an optional Phase 3.5 validation script and is not an engine
dependency. It compares move generation and resulting boards, not the projects'
different draw rules.

Visualization is also dependency-free and consumes ordinary `play_game` records;
it does not change board, move, search, or learning interfaces.

OpenSpiel remains an optional evaluation dependency. Its adapter converts
segmented jump actions into complete engine moves and does not alter the engine
or RL contracts. Gauntlet summaries separately count OpenSpiel's earlier
40-captureless-ply boundary as `adjudicated_draws`.

Raven is likewise optional and is used only as a move selector. Its worker is
isolated from engine state; every returned move is revalidated by this engine,
which retains sole authority over wins and draws. The randomized Raven
cross-check compares complete legal move paths before evaluation use. The
tested Raven revision is pinned through `external/raven-checkers` as a Git
submodule.
