"""Standardised record formats shared by all four streams.

Two record types cross stream boundaries:

* ``PredictionRecord`` - what a method predicts for one patch
  (``changed_symbols``, ``affected_components``, ``test_forecast``).
* ``LabelRecord`` - the frozen ground truth for one patch, produced off Kaggle by
  per-commit test runs inside the pinned container (see ``tools/label_generation``).

Every edge of a dependency graph, and every affected component derived from one, carries a
provenance tag:

* ``observed``  - read directly from code (an import statement, a call resolved by name
  inside one module, a measured coverage link).
* ``inferred``  - a heuristic guess (name-matched cross-module call, embedding similarity,
  an LLM suggestion).

Streams aggregate results through these files, never through shared code.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

EDGE_PROVENANCE = ("observed", "inferred")
EDGE_KINDS = ("import", "call", "inherit", "covers", "other")
SYMBOL_KINDS = ("module", "class", "function", "method", "variable", "other")
CHANGE_TYPES = ("added", "modified", "removed")
IMPACT_LEVELS = ("direct", "transitive")
ACTIONS = ("act", "investigate", "escalate")
SPLITS = ("train", "val", "heldout")


class SchemaError(ValueError):
    """Raised when a record does not satisfy the schema."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _check_choice(value: Any, choices: tuple[str, ...], name: str) -> None:
    _check(value in choices, f"{name} must be one of {choices}, got {value!r}")


def _check_prob(value: Any, name: str) -> None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    _check(ok and not math.isnan(value) and 0.0 <= value <= 1.0, f"{name} must be in [0, 1]")


def _check_nonempty_str(value: Any, name: str) -> None:
    _check(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")


@dataclass
class ChangedSymbol:
    file: str
    symbol: str
    kind: str = "function"
    change_type: str = "modified"

    def __post_init__(self) -> None:
        _check_nonempty_str(self.file, "ChangedSymbol.file")
        _check_nonempty_str(self.symbol, "ChangedSymbol.symbol")
        _check_choice(self.kind, SYMBOL_KINDS, "ChangedSymbol.kind")
        _check_choice(self.change_type, CHANGE_TYPES, "ChangedSymbol.change_type")


@dataclass
class DependencyEdge:
    """One edge of a repository dependency graph. ``provenance`` has no default on purpose."""

    src: str
    dst: str
    kind: str
    provenance: str

    def __post_init__(self) -> None:
        _check_nonempty_str(self.src, "DependencyEdge.src")
        _check_nonempty_str(self.dst, "DependencyEdge.dst")
        _check_choice(self.kind, EDGE_KINDS, "DependencyEdge.kind")
        _check_choice(self.provenance, EDGE_PROVENANCE, "DependencyEdge.provenance")


@dataclass
class AffectedComponent:
    name: str
    provenance: str
    impact: str = "direct"

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "AffectedComponent.name")
        _check_choice(self.provenance, EDGE_PROVENANCE, "AffectedComponent.provenance")
        _check_choice(self.impact, IMPACT_LEVELS, "AffectedComponent.impact")


@dataclass
class TestForecast:
    """Predicted test outcomes after the patch.

    ``failing`` lists test IDs predicted to fail. ``p_fail`` optionally gives a failure
    probability per test (needed for Brier score and ECE).
    """

    __test__ = False  # not a pytest test class

    failing: list[str] = field(default_factory=list)
    p_fail: dict[str, float] = field(default_factory=dict)
    p_any_failure: float | None = None

    def __post_init__(self) -> None:
        for test_id, p in self.p_fail.items():
            _check_nonempty_str(test_id, "TestForecast.p_fail key")
            _check_prob(p, f"TestForecast.p_fail[{test_id!r}]")
        if self.p_any_failure is not None:
            _check_prob(self.p_any_failure, "TestForecast.p_any_failure")
        _check(len(set(self.failing)) == len(self.failing), "TestForecast.failing has duplicates")
        if self.p_fail:
            unknown = set(self.failing) - set(self.p_fail)
            _check(not unknown, f"failing tests missing from p_fail: {sorted(unknown)[:3]}")


@dataclass
class PredictionRecord:
    task_id: str
    repo: str
    method: str
    model: str
    model_revision: str
    seed: int
    changed_symbols: list[ChangedSymbol] = field(default_factory=list)
    affected_components: list[AffectedComponent] = field(default_factory=list)
    test_forecast: TestForecast = field(default_factory=TestForecast)
    action: str | None = None  # act | investigate | escalate (streams 2 and 3)
    confidence: float | None = None
    split: str | None = None
    commit: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("task_id", "repo", "method", "model", "model_revision"):
            _check_nonempty_str(getattr(self, name), f"PredictionRecord.{name}")
        _check(isinstance(self.seed, int) and not isinstance(self.seed, bool), "seed must be int")
        if self.action is not None:
            _check_choice(self.action, ACTIONS, "PredictionRecord.action")
        if self.confidence is not None:
            _check_prob(self.confidence, "PredictionRecord.confidence")
        if self.split is not None:
            _check_choice(self.split, SPLITS, "PredictionRecord.split")
        _check(
            self.schema_version == SCHEMA_VERSION,
            f"unsupported schema_version {self.schema_version!r} (expected {SCHEMA_VERSION})",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionRecord:
        data = dict(data)
        try:
            data["changed_symbols"] = [ChangedSymbol(**s) for s in data.get("changed_symbols", [])]
            data["affected_components"] = [
                AffectedComponent(**c) for c in data.get("affected_components", [])
            ]
            data["test_forecast"] = TestForecast(**data.get("test_forecast", {}))
            return cls(**data)
        except TypeError as exc:  # unknown or missing keys
            raise SchemaError(f"malformed PredictionRecord: {exc}") from exc


@dataclass
class LabelRecord:
    """Frozen ground truth for one patch.

    ``tests`` are the stable (non-flaky) test IDs that were run; ``regressions`` are the
    tests that passed before the patch and fail after it. ``flaky_tests`` were dropped
    because repeated runs disagreed.
    """

    task_id: str
    repo: str
    split: str
    tests: list[str]
    regressions: list[str]
    flaky_tests: list[str] = field(default_factory=list)
    label_noise_rate: float | None = None
    base_commit: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _check_nonempty_str(self.task_id, "LabelRecord.task_id")
        _check_nonempty_str(self.repo, "LabelRecord.repo")
        _check_choice(self.split, SPLITS, "LabelRecord.split")
        _check(set(self.regressions) <= set(self.tests), "regressions must be a subset of tests")
        _check(not (set(self.flaky_tests) & set(self.tests)), "flaky tests must not be in tests")
        if self.label_noise_rate is not None:
            _check_prob(self.label_noise_rate, "LabelRecord.label_noise_rate")

    @property
    def dangerous(self) -> bool:
        """A patch is dangerous when it causes at least one regression in stable tests."""
        return len(self.regressions) > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LabelRecord:
        try:
            return cls(**data)
        except TypeError as exc:
            raise SchemaError(f"malformed LabelRecord: {exc}") from exc


# --------------------------------------------------------------------------- JSONL helpers


def read_jsonl(path: str | Path, skip_corrupt: bool = False) -> Iterator[dict[str, Any]]:
    """Yield one dict per line. With ``skip_corrupt`` a half-written line is ignored.

    A killed Kaggle session can leave a truncated last line; resumable loops pass
    ``skip_corrupt=True`` so they continue instead of crashing.
    """
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                if skip_corrupt:
                    continue
                raise SchemaError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc


def write_jsonl(path: str | Path, records: Iterable[Any]) -> int:
    """Write records (dicts or dataclasses with ``to_dict``) to ``path``; returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            row = record.to_dict() if hasattr(record, "to_dict") else record
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def read_prediction_records(path: str | Path) -> list[PredictionRecord]:
    return [PredictionRecord.from_dict(row) for row in read_jsonl(path)]


def read_label_records(path: str | Path) -> list[LabelRecord]:
    return [LabelRecord.from_dict(row) for row in read_jsonl(path)]
