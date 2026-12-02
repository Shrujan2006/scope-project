import json

import pytest

from common.schema import (
    AffectedComponent,
    ChangedSymbol,
    DependencyEdge,
    LabelRecord,
    PredictionRecord,
    SchemaError,
    TestForecast,
    read_jsonl,
    read_prediction_records,
    write_jsonl,
)


def make_record(**overrides):
    base = {
        "task_id": "t1",
        "repo": "r",
        "method": "random",
        "model": "m",
        "model_revision": "rev",
        "seed": 0,
        "changed_symbols": [ChangedSymbol("a.py", "a.f")],
        "affected_components": [AffectedComponent("a", provenance="observed")],
        "test_forecast": TestForecast(failing=["t::x"], p_fail={"t::x": 0.9, "t::y": 0.1}),
    }
    base.update(overrides)
    return PredictionRecord(**base)


def test_prediction_roundtrip_through_jsonl(tmp_path):
    path = tmp_path / "p.jsonl"
    record = make_record(action="investigate", confidence=0.4, split="val")
    write_jsonl(path, [record])
    (loaded,) = read_prediction_records(path)
    assert loaded == record
    assert json.loads(path.read_text())["test_forecast"]["failing"] == ["t::x"]


def test_edge_provenance_is_required_and_validated():
    with pytest.raises(TypeError):
        DependencyEdge("a", "b", "call")  # provenance has no default
    with pytest.raises(SchemaError):
        DependencyEdge("a", "b", "call", "guessed")
    assert DependencyEdge("a", "b", "call", "inferred").provenance == "inferred"


def test_affected_component_requires_provenance():
    with pytest.raises(SchemaError):
        AffectedComponent("a", provenance="maybe")


@pytest.mark.parametrize(
    "overrides",
    [
        {"task_id": ""},
        {"seed": True},
        {"action": "ignore"},
        {"confidence": 1.5},
        {"split": "test"},
        {"schema_version": "9.9"},
    ],
)
def test_invalid_prediction_records_are_rejected(overrides):
    with pytest.raises(SchemaError):
        make_record(**overrides)


def test_forecast_validation():
    with pytest.raises(SchemaError):
        TestForecast(p_fail={"t": 1.2})
    with pytest.raises(SchemaError):
        TestForecast(failing=["a", "a"])
    with pytest.raises(SchemaError):
        TestForecast(failing=["z"], p_fail={"a": 0.5})  # failing test missing from p_fail


def test_label_record_rules():
    ok = LabelRecord("t", "r", "train", tests=["a", "b"], regressions=["b"], flaky_tests=["c"])
    assert ok.dangerous
    assert not LabelRecord("t", "r", "train", tests=["a"], regressions=[]).dangerous
    with pytest.raises(SchemaError):
        LabelRecord("t", "r", "train", tests=["a"], regressions=["zz"])
    with pytest.raises(SchemaError):
        LabelRecord("t", "r", "train", tests=["a"], regressions=[], flaky_tests=["a"])
    with pytest.raises(SchemaError):
        LabelRecord("t", "r", "dev", tests=["a"], regressions=[])


def test_malformed_dict_raises_schema_error():
    with pytest.raises(SchemaError):
        PredictionRecord.from_dict({"task_id": "t"})


def test_read_jsonl_corrupt_line(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"a": \n', encoding="utf-8")
    with pytest.raises(SchemaError):
        list(read_jsonl(path))
    assert list(read_jsonl(path, skip_corrupt=True)) == [{"a": 1}]
    assert list(read_jsonl(tmp_path / "missing.jsonl")) == []
