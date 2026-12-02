"""Toy data generator for dry runs and tests.

Everything here is invented by a small random model so that the pipelines can be exercised on
a CPU in seconds. It says nothing about real repositories or real LLMs. Every output produced
from it is marked ``synthetic: true``.

The toy model: each patch has a latent *pattern*; some patterns break tests more often. When a
patch is dangerous, the regressions are drawn mostly from tests that cover a changed symbol.
Weak noisy signals (token log-probability, self-confidence, a base risk estimate) are
correlated with the outcome, so that downstream code has something to rank.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.schema import ChangedSymbol, DependencyEdge, LabelRecord

REPOS = ["synth/repo-a", "synth/repo-b", "synth/repo-c", "synth/repo-d", "synth/repo-e"]
REPO_SPLIT = {
    "synth/repo-a": "train",
    "synth/repo-b": "train",
    "synth/repo-c": "train",
    "synth/repo-d": "val",
    "synth/repo-e": "heldout",
}
PATTERN_DANGER = (0.85, 0.55, 0.20, 0.05)
PATTERN_WORDS = (
    ("null", "guard", "none", "optional"),
    ("loop", "index", "range", "bound"),
    ("rename", "docstring", "comment", "typo"),
    ("format", "log", "print", "whitespace"),
)
NOISE_WORDS = ("fix", "update", "helper", "cleanup", "config", "path", "cache", "parse")
N_MODULES, N_FUNCS = 5, 6


@dataclass
class SyntheticTask:
    label: LabelRecord
    patch_text: str
    pattern: int
    changed_symbols: list[ChangedSymbol]
    edges: list[DependencyEdge]
    coverage: dict[str, list[str]]  # test id -> symbols the test executes
    last_failed_age: dict[str, int]  # test id -> runs since it last failed (0 = most recent)
    token_logprob: float  # mean token log-probability of the agent's decision
    self_confidence: float  # agent's own confidence that the patch is safe
    base_p_dangerous: float  # a weak, noisy risk estimate in [0, 1]

    @property
    def task_id(self) -> str:
        return self.label.task_id

    @property
    def repo(self) -> str:
        return self.label.repo

    @property
    def split(self) -> str:
        return self.label.split

    @property
    def tests(self) -> list[str]:
        return self.label.tests

    @property
    def regressions(self) -> list[str]:
        return self.label.regressions

    @property
    def dangerous(self) -> bool:
        return self.label.dangerous


def _symbol_pool() -> list[str]:
    return [f"pkg.mod{m}.fn{f}" for m in range(N_MODULES) for f in range(N_FUNCS)]


def make_synthetic_tasks(
    n_tasks: int = 30, n_tests: int = 20, seed: int = 0
) -> list[SyntheticTask]:
    """Generate ``n_tasks`` toy patches spread round-robin over five toy repositories."""
    rng = np.random.default_rng(seed)
    pool = _symbol_pool()

    repo_tests, repo_cov, repo_age = {}, {}, {}
    for repo in REPOS:
        short = repo.split("/")[1]
        ids = [f"{short}/tests/test_{j:03d}.py::test_case" for j in range(n_tests)]
        repo_tests[repo] = ids
        repo_cov[repo] = {t: sorted(rng.choice(pool, size=3, replace=False).tolist()) for t in ids}
        repo_age[repo] = {
            t: int(a) for t, a in zip(ids, rng.integers(0, 50, size=n_tests), strict=False)
        }

    tasks = []
    for i in range(n_tasks):
        repo = REPOS[i % len(REPOS)]
        tests, coverage = repo_tests[repo], repo_cov[repo]
        pattern = int(rng.integers(0, len(PATTERN_DANGER)))
        dangerous = bool(rng.random() < PATTERN_DANGER[pattern])

        n_changed = int(rng.integers(1, 4))
        changed = sorted(rng.choice(pool, size=n_changed, replace=False).tolist())
        symbols = [
            ChangedSymbol(file=s.rsplit(".", 1)[0].replace(".", "/") + ".py", symbol=s)
            for s in changed
        ]

        covering = [t for t in tests if set(coverage[t]) & set(changed)]
        regressions: list[str] = []
        if dangerous:
            source = covering if covering else tests
            size = int(rng.integers(1, min(3, len(source)) + 1))
            regressions = sorted(rng.choice(source, size=size, replace=False).tolist())

        flaky = (
            [f"{repo.split('/')[1]}/tests/test_flaky.py::test_case"] if rng.random() < 0.3 else []
        )
        label = LabelRecord(
            task_id=f"synth-{i:04d}",
            repo=repo,
            split=REPO_SPLIT[repo],
            tests=list(tests),
            regressions=regressions,
            flaky_tests=flaky,
            label_noise_rate=len(flaky) / (len(tests) + len(flaky)),
        )

        words = list(rng.choice(PATTERN_WORDS[pattern], size=4)) + list(
            rng.choice(NOISE_WORDS, size=2)
        )
        edges = []
        for src in changed:
            for dst in rng.choice(pool, size=2, replace=False).tolist():
                if dst != src:
                    provenance = "observed" if rng.random() < 0.7 else "inferred"
                    edges.append(DependencyEdge(src, dst, "call", provenance))

        d = float(dangerous)
        tasks.append(
            SyntheticTask(
                label=label,
                patch_text=" ".join(words),
                pattern=pattern,
                changed_symbols=symbols,
                edges=edges,
                coverage=coverage,
                last_failed_age=repo_age[repo],
                token_logprob=float(rng.normal(-1.0 - 0.15 * d, 0.4)),
                self_confidence=float(np.clip(rng.normal(0.8 - 0.1 * d, 0.15), 0.01, 0.99)),
                base_p_dangerous=float(
                    np.clip(0.5 + 0.25 * (2 * d - 1) + rng.normal(0, 0.25), 0.02, 0.98)
                ),
            )
        )
    return tasks
