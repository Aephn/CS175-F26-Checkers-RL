"""Plot WR training curves and per-benchmark metrics from ``data_eval`` results.

``data_eval`` returns ``{episode: {suite: stats}}`` (``engines`` nests one more
level, ``{name: stats}``). ``flatten_results`` turns that into one series per
baseline, and each plot packs every baseline onto a single axes, one line per
baseline, x = training episode.

    results = data_eval("checkpoints/td", other_model_dir="checkpoints/dqn")
    plot_win_rate_by_color(results)   # Black-side figure and White-side figure
    plot_metric(results, "game_length.avg", "Avg game length", "Plies")
"""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib import pyplot as plt

Results = dict[int, dict[str, object]]
Series = dict[str, dict[int, dict[str, object]]]  # baseline -> episode -> stats

# Fixed color per baseline so every figure uses the same legend colors, even
# when a run is missing some baselines (e.g. no matching other-model episodes).
BASELINE_COLORS = {
    "self_play": "tab:blue",
    "other_model": "tab:orange",
    "random": "tab:green",
    "engine:alpha_beta_d4": "tab:red",
    "engine:mcts_500": "tab:purple",
    "engine:raven_d4": "tab:brown",
}


def plot_training_curve(episodes, rewards):
    """Plot reward against training episode.

    episodes: x values, the episode numbers.
    rewards: y values, one reward per episode.
    """
    plt.plot(episodes, rewards)
    plt.xlabel("Episodes")
    plt.ylabel("Rewards")
    plt.title("Training Curve")
    plt.show()


# ---------------------------------------------------------------------------
# Data shaping
# ---------------------------------------------------------------------------


def load_results(path: Path | str) -> Results:
    """Load a ``data_eval`` JSON dump, turning episode keys back into ints.

    path: file written by ``data_eval(..., output_json=path)``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(episode): suites for episode, suites in raw.items()}


def flatten_results(results: Results) -> Series:
    """Regroup results by baseline instead of by episode.

    results: ``data_eval`` output, ``{episode: {suite: stats}}``.
    Returns ``{baseline: {episode: stats}}``, with engines named ``engine:<name>``.
    """
    series: Series = {}
    for episode, suites in results.items():
        for suite, stats in suites.items():
            if suite == "engines":
                for name, engine_stats in stats.items():
                    series.setdefault(f"engine:{name}", {})[episode] = engine_stats
            else:
                series.setdefault(suite, {})[episode] = stats
    return series


def _get(stats: dict, key: str) -> float:
    """Read a nested stat by dotted key.

    stats: one suite's stats dict.
    key: path such as ``as_black.win_rate`` or ``game_length.avg``.
    """
    value = stats
    for part in key.split("."):
        value = value[part]
    return value


def metric_series(results: Results, key: str) -> dict[str, tuple[list[int], list[float]]]:
    """Return one ``(episodes, values)`` line per baseline for a metric.

    results: ``data_eval`` output.
    key: dotted metric key, see ``plot_metric``.
    """
    out = {}
    for baseline, by_episode in flatten_results(results).items():
        episodes = sorted(by_episode)
        out[baseline] = (episodes, [_get(by_episode[e], key) for e in episodes])
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_metric(
    results: Results,
    key: str,
    title: str,
    ylabel: str | None = None,
    percent: bool = False,
    save_path: Path | str | None = None,
    show: bool = True,
):
    """Draw one figure with one line per baseline for a single metric.

    results: ``data_eval`` output.
    key: dotted metric key, such as ``win_rate``, ``draw_rate``, ``score``,
        ``as_black.win_rate``, ``as_white.win_rate``, ``game_length.avg`` or
        ``candidate_pieces.avg``.
    title: figure title.
    ylabel: y-axis label. Defaults to ``title``.
    percent: scale rates to 0-100 and fix the y-axis to that range.
    save_path: optional image path to save to.
    show: call ``plt.show()`` when True.
    Returns the matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for baseline, (episodes, values) in metric_series(results, key).items():
        if percent:
            values = [v * 100 for v in values]
        ax.plot(
            episodes,
            values,
            marker="o",
            label=baseline,
            color=BASELINE_COLORS.get(baseline),
        )
    ax.set_xlabel("Training episodes")
    ax.set_ylabel(ylabel or title)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    if percent:
        ax.set_ylim(0, 100)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_win_rate_by_color(
    results: Results, save_dir: Path | str | None = None, show: bool = True
):
    """Draw win rate as Black and as White, each with every baseline.

    results: ``data_eval`` output.
    save_dir: optional folder; writes ``wr_black.png`` and ``wr_white.png``.
    show: call ``plt.show()`` when True.
    Returns the two figures, Black first.
    """
    figs = []
    for color in ("black", "white"):
        path = Path(save_dir) / f"wr_{color}.png" if save_dir else None
        figs.append(
            plot_metric(
                results,
                f"as_{color}.win_rate",
                f"Win rate as {color.title()} vs baselines",
                "Win rate (%)",
                percent=True,
                save_path=path,
                show=False,
            )
        )
    if show:
        plt.show()
    return figs


def plot_all(results: Results, save_dir: Path | str | None = None, show: bool = True):
    """Draw every standard plot: Black/White WR, overall WR, draw rate, score,
    game length (avg/min/max) and remaining pieces.

    results: ``data_eval`` output.
    save_dir: optional folder to save each figure into as a PNG.
    show: call ``plt.show()`` when True.
    Returns the list of figures.
    """
    specs = [
        ("win_rate", "Overall win rate", "Win rate (%)", True),
        ("draw_rate", "Overall draw rate", "Draw rate (%)", True),
        ("score", "Score (WR + draw/2)", "Score (%)", True),
        ("game_length.avg", "Average game length", "Plies", False),
        ("game_length.min", "Shortest game", "Plies", False),
        ("game_length.max", "Longest game", "Plies", False),
        ("candidate_pieces.avg", "Avg remaining pieces (checkpoint)", "Pieces", False),
        ("opponent_pieces.avg", "Avg remaining pieces (opponent)", "Pieces", False),
    ]
    figs = plot_win_rate_by_color(results, save_dir, show=False)
    for key, title, ylabel, percent in specs:
        path = Path(save_dir) / f"{key.replace('.', '_')}.png" if save_dir else None
        figs.append(
            plot_metric(results, key, title, ylabel, percent, save_path=path, show=False)
        )
    if show:
        plt.show()
    return figs


def plot_wr_histogram(
    results: Results,
    key: str = "win_rate",
    bins: int = 10,
    save_path: Path | str | None = None,
    show: bool = True,
):
    """Draw a histogram of per-checkpoint win rates, one series per baseline.

    results: ``data_eval`` output.
    key: win-rate metric key, such as ``win_rate`` or ``as_black.win_rate``.
    bins: number of bins across 0-100%.
    save_path: optional image path to save to.
    show: call ``plt.show()`` when True.
    Returns the matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for baseline, (_, values) in metric_series(results, key).items():
        ax.hist(
            [v * 100 for v in values], bins=bins, range=(0, 100), alpha=0.5, label=baseline
        )
    ax.set_xlabel("Win rate (%)")
    ax.set_ylabel("Checkpoints")
    ax.set_title("Distribution of win rates across checkpoints")
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


"""

Recorded videos of headless checkers draws, shortest games, longest games, etc...

Per checkpoint test:
- 200 games per (100 white, 100 black)
- WR% Benchmarks:
    - Other model (DQN, same # of examples.)
    - Random
    - Engines/Other implementations (MCTS, raven-checkers)


Need to include:
histogram WRs of pairings against benchmarks
Graph of WR against benchmarks against different model benchmarks (engine, random, etc..)
TD(lambda) vs DQN on comperable sets of episodes trained
Need to be invariant of who starts (black/white)
"""
