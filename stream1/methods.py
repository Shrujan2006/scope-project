"""Stream 1 predictors. Each returns ``{test_id: probability the test fails after the patch}``.

Implemented: the two trivial baselines. Everything else is a TODO stub and raises.
"""

from __future__ import annotations

import numpy as np

from common.synthetic import SyntheticTask

METHOD_STATUS = {
    "random": "implemented",
    "all_tests_affected": "implemented",
    "llm_self_review": "todo",
    "graph": "todo",
    "llm_forecast": "todo",
    "hybrid": "todo",
}


def random_baseline(task: SyntheticTask, rng: np.random.Generator) -> dict[str, float]:
    """Every test gets an independent uniform random failure probability."""
    return {t: float(rng.random()) for t in task.tests}


def all_tests_affected(task: SyntheticTask) -> dict[str, float]:
    """Heuristic baseline: predict that every test fails."""
    return {t: 1.0 for t in task.tests}


def llm_self_review(task: SyntheticTask) -> dict[str, float]:
    """TODO: ask the model to review its own patch and forecast failing tests (via CachedLLM)."""
    raise NotImplementedError("TODO: stream1 llm_self_review baseline")


def graph_predictor(task: SyntheticTask) -> dict[str, float]:
    """TODO: forecast from AST/NetworkX dependency paths (see stream1/graph.py)."""
    raise NotImplementedError("TODO: stream1 graph predictor")


def llm_forecast(task: SyntheticTask) -> dict[str, float]:
    """TODO: structured LLM forecast conditioned on the changed symbols and the graph."""
    raise NotImplementedError("TODO: stream1 llm forecast")


def hybrid(task: SyntheticTask) -> dict[str, float]:
    """TODO: combine graph features and LLM forecast (scikit-learn / XGBoost / LightGBM)."""
    raise NotImplementedError("TODO: stream1 hybrid model")
