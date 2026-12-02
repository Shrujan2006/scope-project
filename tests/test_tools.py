from pathlib import Path

import pytest

from common.data import verify_manifest
from common.models import load_registry
from tools.freeze_manifest import build_manifest
from tools.label_generation.generate_labels import (
    aggregate_runs,
    build_label_record,
    docker_test_command,
    label_noise_rate,
    main,
    parse_junit_xml,
)
from tools.pin_models import pin_in_text

JUNIT = """<testsuites><testsuite>
  <testcase classname="tests.test_a" name="test_ok"/>
  <testcase classname="tests.test_a" name="test_bad"><failure message="x"/></testcase>
  <testcase classname="tests.test_a" name="test_err"><error message="x"/></testcase>
  <testcase classname="tests.test_a" name="test_skip"><skipped/></testcase>
</testsuite></testsuites>"""


def test_parse_junit_xml():
    assert parse_junit_xml(JUNIT) == {
        "tests.test_a::test_ok": "passed",
        "tests.test_a::test_bad": "failed",
        "tests.test_a::test_err": "failed",
        "tests.test_a::test_skip": "skipped",
    }


def test_flaky_tests_are_detected_across_repeats():
    runs = [
        {"a": "passed", "b": "passed", "c": "failed"},
        {"a": "passed", "b": "failed", "c": "failed"},
        {"a": "passed", "b": "passed", "c": "failed"},
    ]
    stable, flaky = aggregate_runs(runs)
    assert stable == {"a": "passed", "c": "failed"}
    assert flaky == ["b"]


def test_test_missing_from_a_run_is_dropped_not_flaky():
    stable, flaky = aggregate_runs([{"a": "passed", "b": "passed"}, {"a": "passed"}])
    assert stable == {"a": "passed"} and flaky == []


def test_label_record_from_before_and_after_runs():
    task = {"task_id": "t1", "repo": "org/r", "split": "train", "base_commit": "abc"}
    before = [{"a": "passed", "b": "passed", "c": "passed", "d": "failed", "e": "passed"}] * 3
    after = [
        {"a": "passed", "b": "failed", "c": "passed", "d": "failed", "e": "passed"},
        {"a": "passed", "b": "failed", "c": "failed", "d": "failed", "e": "passed"},
        {"a": "passed", "b": "failed", "c": "passed", "d": "failed", "e": "passed"},
    ]
    record = build_label_record(task, before, after)
    assert record.regressions == ["b"]  # passes before, fails after, stable
    assert record.flaky_tests == ["c"]  # flips between repeats: removed from the labels
    assert record.tests == ["a", "b", "d", "e"]
    assert record.dangerous
    assert record.label_noise_rate == pytest.approx(1 / 5)  # 1 flaky of 5 tests seen
    assert label_noise_rate(0, 0) == 0.0


def test_docker_command_is_isolated_and_uses_xdist_and_coverage(tmp_path):
    cmd = docker_test_command("img@sha256:" + "0" * 64, tmp_path)
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "-n" in cmd and "--cov" in cmd
    assert any(part.startswith("--junitxml=") for part in cmd)


def test_cli_refuses_unpinned_image_and_defaults_to_plan_only(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id": "t", "repo": "r", "split": "train"}\n')
    with pytest.raises(SystemExit):
        main(["--tasks", str(tasks), "--image", "python:3.11-slim"])  # tag only, not a digest
    assert main(["--tasks", str(tasks), "--image", "python@sha256:" + "a" * 64]) == 0
    assert "plan only" in capsys.readouterr().out


def test_manifest_roundtrip(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "x.jsonl").write_text("{}\n")
    (tmp_path / "README.md").write_text("ignored")
    manifest = build_manifest(tmp_path, "0.1", "digest")
    assert list(manifest["files"]) == ["labels/x.jsonl"]
    import json

    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert verify_manifest(tmp_path) == []


def test_pin_in_text_rewrites_only_the_named_model():
    text = (
        "models:\n"
        "  a:\n    hf_id: org/a\n    revision: TODO_PIN_ON_DAY_1\n    role: main\n"
        "  b:\n    hf_id: org/b\n    revision: TODO_PIN_ON_DAY_1\n    role: main\n"
    )
    out = pin_in_text(text, "b", "f" * 40)
    assert out.count("TODO_PIN_ON_DAY_1") == 1
    assert "revision: " + "f" * 40 in out.split("  b:")[1]
    with pytest.raises(KeyError):
        pin_in_text(text, "zzz", "f" * 40)


def test_pin_in_text_works_on_the_real_config():
    text = (Path(__file__).resolve().parents[1] / "configs" / "models.yaml").read_text(
        encoding="utf-8"
    )
    for key in load_registry().models:
        assert pin_in_text(text, key, "a" * 40) != text
