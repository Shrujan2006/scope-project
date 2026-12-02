"""Stream 3 test rankers. Each returns the test IDs in the order they would be executed.

Selective verification runs only the first ``k`` of a ranking and checks whether a failure
shows up among them.
"""

from __future__ import annotations

import numpy as np

from common.synthetic import SyntheticTask

METHOD_STATUS = {
    "full_suite": "implemented",
    "random_k": "implemented",
    "coverage_k": "implemented",
    "recent_failed_k": "implemented",
    "info_gain_k": "todo",
}


def full_suite(task: SyntheticTask) -> list[str]:
    """Run everything (k is the whole suite)."""
    return list(task.tests)


def random_k(task: SyntheticTask, rng: np.random.Generator) -> list[str]:
    order = rng.permutation(len(task.tests))
    return [task.tests[i] for i in order]


def coverage_k(task: SyntheticTask) -> list[str]:
    """Tests ordered by how many changed symbols they execute (ties broken by test id)."""
    changed = {s.symbol for s in task.changed_symbols}
    score = {t: len(changed & set(task.coverage[t])) for t in task.tests}
    return sorted(task.tests, key=lambda t: (-score[t], t))


def recent_failed_k(task: SyntheticTask) -> list[str]:
    """Tests that failed most recently first (ties broken by test id)."""
    return sorted(task.tests, key=lambda t: (task.last_failed_age[t], t))


def info_gain_k(task: SyntheticTask) -> list[str]:
    """TODO: rank tests by expected information gain across competing predictions."""
    raise NotImplementedError("TODO: stream3 information-gain ranking")
