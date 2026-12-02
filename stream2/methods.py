"""Stream 2 deferral signals.

Each signal maps a replayed agent decision to a risk score in which larger means "more likely
dangerous". An agent defers (investigates or escalates) when risk >= a threshold; sweeping
the threshold gives the dangerous-change-recall vs false-deferral-rate curve.

Stream 2 uses its own basic predictor or the frozen labels. It never imports another stream.
"""

from __future__ import annotations

import math

import numpy as np

from common.metrics import deferral_curve
from common.synthetic import SyntheticTask

METHOD_STATUS = {
    "token_likelihood": "implemented",  # the baseline: threshold on mean token log-probability
    "self_confidence": "implemented",
    "ensemble_disagreement": "todo",
    "graph_risk": "todo",
    "composite_risk": "todo",
}


def token_likelihood_risk(task: SyntheticTask) -> float:
    """Baseline. Risk = 1 - exp(mean token log-prob); low likelihood means high risk."""
    return 1.0 - math.exp(min(task.token_logprob, 0.0))


def self_confidence_risk(task: SyntheticTask) -> float:
    """Risk = 1 - the agent's stated confidence that the patch is safe."""
    return 1.0 - task.self_confidence


def ensemble_disagreement_risk(task: SyntheticTask) -> float:
    """TODO: disagreement between several sampled forecasts (needs the LLM, via CachedLLM)."""
    raise NotImplementedError("TODO: stream2 ensemble disagreement")


def graph_risk(task: SyntheticTask) -> float:
    """TODO: risk from the size and provenance mix of the affected dependency subgraph."""
    raise NotImplementedError("TODO: stream2 graph risk")


def composite_risk(task: SyntheticTask) -> float:
    """TODO: combine the signals above; must address token-position bias in raw likelihoods."""
    raise NotImplementedError("TODO: stream2 composite risk")


def curve_area(is_dangerous: np.ndarray, risk: np.ndarray) -> float:
    """Area under the dangerous-recall vs false-deferral curve (trapezoid rule; 0.5 = chance)."""
    curve = deferral_curve(is_dangerous, risk)
    x = np.array(curve["false_deferral_rate"], dtype=float)
    y = np.array(curve["dangerous_change_recall"], dtype=float)
    if np.isnan(x).any() or np.isnan(y).any():
        return math.nan
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))
