import json

from common import runner
from common.env import get_paths
from common.models import ModelSpec
from common.protocol import load_protocol


def make_ctx(tmp_path, mode, config):
    return runner.RunContext(
        "streamX", config, tmp_path, 0, None, mode, get_paths(), load_protocol()
    )


def test_bootstrap_override_applies_to_dry_runs_only(tmp_path):
    frozen = load_protocol().bootstrap_n
    assert make_ctx(tmp_path, "synthetic", {"bootstrap_n": 50}).n_boot == 50
    assert make_ctx(tmp_path, "real", {"bootstrap_n": 50}).n_boot == frozen


def test_primary_table_flag_reaches_model_resolution(tmp_path, monkeypatch):
    calls = []

    def fake_resolve(key=None, *, primary_table=False, **kwargs):
        calls.append(primary_table)
        return ModelSpec("m", "org/m", "a" * 40, 1.0, "main")

    monkeypatch.setattr(runner, "resolve_model", fake_resolve)
    config = tmp_path / "c.yaml"
    config.write_text("mode: real\nprimary_table: true\n", encoding="utf-8")
    code = runner.run_stream(
        "streamX",
        lambda ctx: runner.RunResult({}, "note", {}),
        ["--config", str(config), "--out", str(tmp_path / "out")],
    )
    assert code == 0 and calls == [True]
    written = json.loads((tmp_path / "out" / "results.json").read_text())
    assert written["synthetic"] is False and "warning" not in written
