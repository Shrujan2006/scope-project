"""Each stream's dry run must write results.json, method_note.md and figures/ on CPU."""

import importlib
import json

import pytest

from common.schema import read_prediction_records

STREAMS = ["stream1", "stream2", "stream3", "stream4"]


@pytest.mark.parametrize("stream", STREAMS)
def test_dry_run_writes_the_three_outputs(stream, tmp_path):
    main = importlib.import_module(f"{stream}.run").main
    out = tmp_path / stream
    code = main(["--out", str(out), "--seed", "0", "--limit", "20"])
    assert code == 0

    results = json.loads((out / "results.json").read_text())
    assert results["synthetic"] is True
    assert "not research results" in results["warning"]
    assert results["stream"] == stream
    assert results["results"]
    assert set(results["methods_status"].values()) <= {"implemented", "todo"}
    assert "todo" in results["methods_status"].values()  # unfinished parts are marked, not faked

    note = (out / "method_note.md").read_text()
    assert "SYNTHETIC DRY RUN" in note

    figures = list((out / "figures").glob("*.png"))
    assert figures and all(f.stat().st_size > 0 for f in figures)


@pytest.mark.parametrize("stream", STREAMS)
def test_same_seed_gives_identical_metrics(stream, tmp_path):
    main = importlib.import_module(f"{stream}.run").main
    for name in ("a", "b"):
        assert main(["--out", str(tmp_path / name), "--seed", "3", "--limit", "20"]) == 0
    a = json.loads((tmp_path / "a" / "results.json").read_text())
    b = json.loads((tmp_path / "b" / "results.json").read_text())
    assert a["results"] == b["results"]


def test_stream1_predictions_validate_against_the_schema(tmp_path):
    from stream1.run import main

    assert main(["--out", str(tmp_path), "--limit", "10"]) == 0
    records = read_prediction_records(tmp_path / "predictions.jsonl")
    assert {r.method for r in records} == {"random", "all_tests_affected"}
    assert all(r.test_forecast.p_fail for r in records)


@pytest.mark.parametrize("stream", STREAMS)
def test_real_mode_stops_with_a_clear_message_instead_of_inventing_results(
    stream, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("SCOPE_DATA_DIR", str(tmp_path / "no-data"))
    main = importlib.import_module(f"{stream}.run").main
    code = main(["--out", str(tmp_path / "out"), "--mode", "real"])
    assert code == 2
    assert "No frozen data" in capsys.readouterr().out
    assert not (tmp_path / "out" / "results.json").exists()
