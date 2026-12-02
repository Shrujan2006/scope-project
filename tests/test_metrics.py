"""Hand-checkable metric cases. Each expected value is worked out in the comment above it."""

import math

import numpy as np
import pytest

from common.metrics import (
    accuracy,
    bootstrap_ci,
    brier_score,
    calibration_bins,
    dangerous_change_recall,
    deferral_curve,
    detected_at_k,
    expected_calibration_error,
    f1_score,
    false_deferral_rate,
    precision_recall_f1,
)


def test_accuracy():
    # 3 of 4 predictions match
    assert accuracy([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75


def test_f1_precision_recall():
    # tp=2, fp=0, fn=1 -> precision 1, recall 2/3, f1 = 2*1*(2/3)/(1+2/3) = 0.8
    p, r, f1 = precision_recall_f1([1, 1, 1, 0], [1, 1, 0, 0])
    assert (p, round(r, 6), round(f1, 6)) == (1.0, round(2 / 3, 6), 0.8)
    assert f1_score([1, 1, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.8)


def test_f1_is_zero_when_nothing_predicted_positive():
    assert f1_score([1, 1, 0], [0, 0, 0]) == 0.0
    assert f1_score([0, 0, 0], [0, 0, 0]) == 0.0


def test_brier():
    # ((0.8-1)^2 + (0.3-0)^2) / 2 = (0.04 + 0.09) / 2 = 0.065
    assert brier_score([1, 0], [0.8, 0.3]) == pytest.approx(0.065)


def test_ece_single_bin():
    # all four predictions say 0.9, 3 of 4 are positive: |0.75 - 0.9| = 0.15
    assert expected_calibration_error([1, 1, 1, 0], [0.9] * 4) == pytest.approx(0.15)


def test_ece_two_bins():
    # bin [0.1,0.2): conf 0.1, positives 1/2 -> 0.4 weighted 1/2 = 0.20
    # bin [0.9,1.0]: conf 0.9, positives 2/2 -> 0.1 weighted 1/2 = 0.05   => 0.25
    assert expected_calibration_error([0, 1, 1, 1], [0.1, 0.1, 0.9, 0.9]) == pytest.approx(0.25)


def test_ece_perfect_and_edge_probability_one():
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == 0.0
    rows = calibration_bins([1], [1.0], n_bins=10)
    assert rows[0]["bin_high"] == 1.0  # p == 1.0 lands in the last bin


def test_invalid_inputs():
    with pytest.raises(ValueError):
        accuracy([0, 1, 2], [0, 1, 1])
    with pytest.raises(ValueError):
        brier_score([1, 0], [0.5])
    with pytest.raises(ValueError):
        expected_calibration_error([1, 0], [1.5, 0.2])


def test_dangerous_recall_and_false_deferral():
    dangerous = [1, 1, 0, 0, 1]
    deferred = [1, 0, 1, 0, 1]
    # 2 of the 3 dangerous changes are deferred; 1 of the 2 safe changes is deferred
    assert dangerous_change_recall(dangerous, deferred) == pytest.approx(2 / 3)
    assert false_deferral_rate(dangerous, deferred) == pytest.approx(0.5)


def test_rates_with_empty_denominator_are_nan():
    assert math.isnan(dangerous_change_recall([0, 0], [1, 0]))
    assert math.isnan(false_deferral_rate([1, 1], [1, 0]))


def test_deferral_curve_endpoints_and_monotonicity():
    dangerous = [1, 0, 1, 0, 0]
    risk = [0.9, 0.2, 0.6, 0.4, 0.1]
    curve = deferral_curve(dangerous, risk)
    fdr, rec = curve["false_deferral_rate"], curve["dangerous_change_recall"]
    assert (fdr[0], rec[0]) == (0.0, 0.0)  # threshold above every score: defer nothing
    assert (fdr[-1], rec[-1]) == (1.0, 1.0)  # threshold at the minimum: defer everything
    assert all(b >= a for a, b in zip(fdr, fdr[1:], strict=False))
    assert all(b >= a for a, b in zip(rec, rec[1:], strict=False))
    # threshold 0.6 defers risks {0.9, 0.6}: both dangerous, no safe one
    i = curve["thresholds"].index(0.6)
    assert (fdr[i], rec[i]) == (0.0, 1.0)


def test_detected_at_k():
    ranking = ["a", "b", "c", "d"]
    assert detected_at_k({"c"}, ranking, 3) == 1.0
    assert detected_at_k({"d"}, ranking, 3) == 0.0
    assert math.isnan(detected_at_k(set(), ranking, 3))


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    yhat = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 1])
    a = bootstrap_ci(accuracy, y, yhat, n_boot=300, seed=7)
    b = bootstrap_ci(accuracy, y, yhat, n_boot=300, seed=7)
    assert (a.low, a.high) == (b.low, b.high)
    assert a.value == pytest.approx(0.8)
    assert a.low <= a.value <= a.high
    assert a.n_valid == 300


def test_bootstrap_constant_data_has_zero_width():
    ci = bootstrap_ci(accuracy, [1, 1, 1, 1], [1, 1, 1, 1], n_boot=50, seed=0)
    assert (ci.value, ci.low, ci.high) == (1.0, 1.0, 1.0)


def test_cluster_bootstrap_resamples_whole_groups():
    # Two groups, one all-correct and one all-wrong: every resample keeps whole groups, so the
    # accuracy of any resample is a multiple of 0.5 (0, 0.5 or 1.0), never an in-between value.
    y = np.array([1, 1, 1, 1])
    yhat = np.array([1, 1, 0, 0])
    groups = ["g1", "g1", "g2", "g2"]
    seen = set()

    def probe(a, b):
        value = accuracy(a, b)
        seen.add(round(value, 6))
        return value

    bootstrap_ci(probe, y, yhat, groups=groups, n_boot=100, seed=1)
    assert seen <= {0.0, 0.5, 1.0}


def test_bootstrap_counts_only_defined_resamples():
    # recall is undefined in resamples that draw no dangerous change
    dangerous = np.array([1, 0, 0, 0, 0, 0])
    deferred = np.array([1, 0, 0, 0, 0, 0])
    ci = bootstrap_ci(dangerous_change_recall, dangerous, deferred, n_boot=200, seed=3)
    assert 0 < ci.n_valid < 200
