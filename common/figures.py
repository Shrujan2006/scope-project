"""Small plotting helpers (matplotlib, headless). Imported lazily so CPU tests need no display."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from common.metrics import calibration_bins


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _title(text: str, synthetic: bool) -> str:
    return f"[SYNTHETIC DRY RUN] {text}" if synthetic else text


def reliability_diagram(
    series: Mapping[str, tuple[Sequence[int], Sequence[float]]],
    path: str | Path,
    title: str,
    n_bins: int = 10,
    synthetic: bool = False,
) -> Path:
    """Reliability (calibration) diagram. ``series`` maps a method name to (y_true, p_pred)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
    for name, (y_true, p_pred) in series.items():
        rows = calibration_bins(y_true, p_pred, n_bins)
        ax.plot(
            [r["mean_confidence"] for r in rows],
            [r["fraction_positive"] for r in rows],
            marker="o",
            label=name,
        )
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(_title(title, synthetic), fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, path)


def line_plot(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    path: str | Path,
    title: str,
    xlabel: str,
    ylabel: str,
    synthetic: bool = False,
) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for name, (xs, ys) in curves.items():
        ax.plot(xs, ys, marker=".", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(_title(title, synthetic), fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, path)


def grouped_bar_plot(
    values: Mapping[str, Mapping[str, float]],
    path: str | Path,
    title: str,
    ylabel: str,
    synthetic: bool = False,
) -> Path:
    """``values[group][series] = height`` drawn as grouped bars."""
    plt = _plt()
    groups = list(values)
    series = sorted({s for g in values.values() for s in g})
    width = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for i, s in enumerate(series):
        heights = [values[g].get(s, 0.0) for g in groups]
        ax.bar([x + i * width for x in range(len(groups))], heights, width=width, label=s)
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(groups))])
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(_title(title, synthetic), fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, path)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    _plt().close(fig)
    return path
