import json
import math
import zipfile

import numpy as np
import pytest

from common.data import FrozenDataError, file_sha256, load_frozen_data, verify_manifest
from common.outputs import restore_previous_session, to_jsonable, write_json, zip_outputs
from common.schema import LabelRecord, write_jsonl


def make_dataset(root):
    (root / "labels").mkdir(parents=True)
    labels = [
        LabelRecord("t1", "r1", "train", tests=["a", "b"], regressions=["b"]),
        LabelRecord("t2", "r2", "heldout", tests=["a"], regressions=[]),
    ]
    write_jsonl(root / "labels" / "r.jsonl", labels)
    (root / "tasks.jsonl").write_text('{"task_id": "t1"}\n', encoding="utf-8")
    (root / "splits.json").write_text(json.dumps({"train": ["r1"], "heldout": ["r2"]}))
    files = {
        "labels/r.jsonl": file_sha256(root / "labels" / "r.jsonl"),
        "tasks.jsonl": file_sha256(root / "tasks.jsonl"),
        "splits.json": file_sha256(root / "splits.json"),
    }
    (root / "manifest.json").write_text(json.dumps({"project": "scope", "files": files}))


def test_frozen_data_loads_and_verifies(tmp_path):
    make_dataset(tmp_path)
    data = load_frozen_data(tmp_path)
    assert len(data.labels) == 2 and data.splits["train"] == ["r1"]
    assert [r.task_id for r in data.labels_for("heldout")] == ["t2"]
    assert verify_manifest(tmp_path) == []


def test_tampered_data_is_rejected(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "tasks.jsonl").write_text('{"task_id": "changed"}\n', encoding="utf-8")
    assert "hash mismatch: tasks.jsonl" in verify_manifest(tmp_path)
    with pytest.raises(FrozenDataError):
        load_frozen_data(tmp_path)


def test_missing_data_gives_an_actionable_message(tmp_path):
    with pytest.raises(FrozenDataError, match="Kaggle Dataset"):
        load_frozen_data(tmp_path / "nothing")


def test_to_jsonable_handles_numpy_nan_and_dataclasses():
    out = to_jsonable({"a": np.float64(0.5), "b": float("nan"), "c": np.array([1, 2]), "d": (1, 2)})
    assert out == {"a": 0.5, "b": None, "c": [1, 2], "d": [1, 2]}
    assert math.isnan(float("nan"))  # sanity: the input really was NaN
    json.dumps(out, allow_nan=False)  # strictly valid JSON


def test_write_json_is_strict_json(tmp_path):
    path = write_json(tmp_path / "r.json", {"x": float("inf")})
    assert json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(c)) == {"x": None}


def test_zip_outputs_skips_checkpoints(tmp_path):
    out = tmp_path / "stream1"
    (out / "figures").mkdir(parents=True)
    (out / "checkpoints").mkdir()
    (out / "results.json").write_text("{}")
    (out / "method_note.md").write_text("note")
    (out / "figures" / "a.png").write_bytes(b"png")
    (out / "checkpoints" / "x.jsonl").write_text("{}")
    archive = zip_outputs(out, tmp_path / "stream1_results.zip")
    names = set(zipfile.ZipFile(archive).namelist())
    assert names == {"stream1/results.json", "stream1/method_note.md", "stream1/figures/a.png"}


def test_restore_previous_session_never_overwrites(tmp_path):
    seed = tmp_path / "seed"
    (seed / "outputs" / "stream1" / "checkpoints").mkdir(parents=True)
    (seed / "cache" / "llm").mkdir(parents=True)
    (seed / "outputs" / "stream1" / "checkpoints" / "loop.jsonl").write_text("old")
    (seed / "cache" / "llm" / "m.jsonl").write_text("cached")
    outputs, cache = tmp_path / "outputs", tmp_path / "cache"
    (outputs / "stream1" / "checkpoints").mkdir(parents=True)
    (outputs / "stream1" / "checkpoints" / "loop.jsonl").write_text("new")

    assert restore_previous_session(seed, outputs, cache) == 1
    assert (outputs / "stream1" / "checkpoints" / "loop.jsonl").read_text() == "new"
    assert (cache / "llm" / "m.jsonl").read_text() == "cached"
    assert restore_previous_session(tmp_path / "does-not-exist", outputs, cache) == 0
