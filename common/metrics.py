"""Evaluation metrics shared by every stream, plus seeded bootstrap confidence intervals.

Definitions (frozen with the protocol):

* ``accuracy``      fraction of correct binary predictions.
* ``f1_score``      F1 of the positive class (label 1). Returns 0.0 when precision and recall
                    are both 0 or undefined, so a method that never predicts a failure scores 0.
* ``brier_score``   mean squared difference between predicted probability and the 0/1 outcome.
* ``expected_calibration_error``
                    equal-width bins on the predicted probability (10 by default); the weighted
                    mean of ``|fraction positive - mean predicted probability|`` per bin.
* ``dangerous_change_recall``
                    among changes that really are dangerous, the fraction the method deferred.
* ``false_deferral_rate``
                    among changes that are safe, the fraction the method deferred anyway.
* ``detected_at_k`` 1.0 if at least one truly failing test is among the first k ranked tests,
                    0.0 if none is, NaN if the patch has no failing test (it is then ignored).

Rates with an empty denominator return NaN rather than a made-up number.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

ArrayLike = Sequence[float] | np.ndarray


def _binary(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == bool:
        return arr.astype(int)
    arr = arr.astype(float)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only 0/1 values")
    return arr.astype(int)


def _same_length(*arrays: np.ndarray) -> None:
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("inputs must have the same length")


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _binary(y_true, "y_true"), _binary(y_pred, "y_pred")
    _same_length(t, p)
    if len(t) == 0:
        return math.nan
    return float(np.mean(t == p))


def precision_recall_f1(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[float, float, float]:
    t, p = _binary(y_true, "y_true"), _binary(y_pred, "y_pred")
    _same_length(t, p)
    tp = int(np.sum((t == 1) & (p == 1)))
    fp = int(np.sum((t == 0) & (p == 1)))
    fn = int(np.sum((t == 1) & (p == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def f1_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return precision_recall_f1(y_true, y_pred)[2]


def brier_score(y_true: ArrayLike, p_pred: ArrayLike) -> float:
    t = _binary(y_true, "y_true")
    p = np.asarray(p_pred, dtype=float)
    _same_length(t, p)
    if len(t) == 0:
        return math.nan
    return float(np.mean((p - t) ** 2))


def calibration_bins(
    y_true: ArrayLike, p_pred: ArrayLike, n_bins: int = 10
) -> list[dict[str, float]]:
    """Per-bin statistics behind the reliability diagram and ECE (empty bins are omitted)."""
    t = _binary(y_true, "y_true")
    p = np.asarray(p_pred, dtype=float)
    _same_length(t, p)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p_pred must lie in [0, 1]")
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)  # p == 1.0 goes in the last bin
    rows = []
    for b in range(n_bins):
        mask = index == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin_low": b / n_bins,
                "bin_high": (b + 1) / n_bins,
                "count": int(mask.sum()),
                "mean_confidence": float(p[mask].mean()),
                "fraction_positive": float(t[mask].mean()),
            }
        )
    return rows


def expected_calibration_error(y_true: ArrayLike, p_pred: ArrayLike, n_bins: int = 10) -> float:
    rows = calibration_bins(y_true, p_pred, n_bins)
    total = sum(r["count"] for r in rows)
    if total == 0:
        return math.nan
    return float(
        sum(r["count"] * abs(r["fraction_positive"] - r["mean_confidence"]) for r in rows) / total
    )


def dangerous_change_recall(is_dangerous: ArrayLike, deferred: ArrayLike) -> float:
    d, f = _binary(is_dangerous, "is_dangerous"), _binary(deferred, "deferred")
    _same_length(d, f)
    n_dangerous = int(d.sum())
    if n_dangerous == 0:
        return math.nan
    return float(np.sum((d == 1) & (f == 1)) / n_dangerous)


def false_deferral_rate(is_dangerous: ArrayLike, deferred: ArrayLike) -> float:
    d, f = _binary(is_dangerous, "is_dangerous"), _binary(deferred, "deferred")
    _same_length(d, f)
    n_safe = int((d == 0).sum())
    if n_safe == 0:
        return math.nan
    return float(np.sum((d == 0) & (f == 1)) / n_safe)


def deferral_curve(
    is_dangerous: ArrayLike, risk: ArrayLike, thresholds: ArrayLike | None = None
) -> dict[str, list[float]]:
    """Sweep a risk threshold: defer when ``risk >= threshold``.

    Returns parallel lists (``thresholds``, ``false_deferral_rate``,
    ``dangerous_change_recall``), ordered from the strictest threshold to the loosest, so
    both rates are non-decreasing along the list.
    """
    d = _binary(is_dangerous, "is_dangerous")
    r = np.asarray(risk, dtype=float)
    _same_length(d, r)
    if thresholds is None:
        inner = np.unique(r)
        thresholds = np.concatenate([[np.inf], inner[::-1]])
    th = np.sort(np.asarray(thresholds, dtype=float))[::-1]
    fdr, rec = [], []
    for t in th:
        deferred = (r >= t).astype(int)
        fdr.append(false_deferral_rate(d, deferred))
        rec.append(dangerous_change_recall(d, deferred))
    return {
        "thresholds": [float(t) for t in th],
        "false_deferral_rate": fdr,
        "dangerous_change_recall": rec,
    }


def detected_at_k(failing: Iterable[str], ranking: Sequence[str], k: int) -> float:
    """1.0 if any truly failing test is among the first ``k`` of ``ranking`` (see module doc)."""
    failing = set(failing)
    if not failing:
        return math.nan
    return 1.0 if failing & set(ranking[:k]) else 0.0


# ------------------------------------------------------------------------------- bootstrap


@dataclass
class BootstrapCI:
    value: float
    low: float
    high: float
    n_valid: int  # resamples whose metric was defined

    def as_dict(self) -> dict[str, float | int]:
        return {
            "value": self.value,
            "ci_low": self.low,
            "ci_high": self.high,
            "n_boot": self.n_valid,
        }


def bootstrap_ci(
    metric_fn: Callable[..., float],
    *arrays: ArrayLike,
    groups: ArrayLike | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI for ``metric_fn(*arrays)``.

    ``groups`` (e.g. a task ID per row) switches to a cluster bootstrap: whole groups are
    resampled, which keeps rows of the same patch together. Resamples where the metric is
    undefined (NaN) are dropped and counted in ``n_valid``.
    """
    arrs = [np.asarray(a) for a in arrays]
    if not arrs:
        raise ValueError("bootstrap_ci needs at least one array")
    _same_length(*arrs)
    n = len(arrs[0])
    value = float(metric_fn(*arrs))
    rng = np.random.default_rng(seed)

    if groups is None:
        members = None
    else:
        g = np.asarray(groups)
        if len(g) != n:
            raise ValueError("groups must have the same length as the data")
        _, inverse = np.unique(g, return_inverse=True)
        members = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]

    stats: list[float] = []
    for _ in range(n_boot):
        if members is None:
            idx = rng.integers(0, n, size=n)
        else:
            chosen = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[c] for c in chosen])
        stat = float(metric_fn(*[a[idx] for a in arrs]))
        if math.isfinite(stat):
            stats.append(stat)
    if not stats:
        return BootstrapCI(value, math.nan, math.nan, 0)
    low, high = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(value, float(low), float(high), len(stats))
