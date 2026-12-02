import pytest

from common.models import (
    ModelPolicyError,
    ModelSpec,
    UnpinnedModelError,
    is_pinned,
    load_registry,
    local_weights_dir,
    resolve_model,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_is_pinned():
    assert is_pinned(SHA)
    assert not is_pinned("TODO_PIN_ON_DAY_1")
    assert not is_pinned("main")
    assert not is_pinned("0123456")  # abbreviated SHAs are not exact pins
    assert not is_pinned(None)


def test_registry_loads_and_defaults_to_7b():
    registry = load_registry()
    assert registry.default_key == "qwen2.5-coder-7b-instruct"
    assert registry.models[registry.default_key].role == "main"
    assert registry.models[registry.primary_table_key].role == "primary_table_only"
    assert "gpt-oss-20b" in registry.models


def test_every_revision_is_a_placeholder_or_an_exact_sha():
    # Branch names, tags and abbreviated SHAs are not pins.
    for spec in load_registry().models.values():
        assert spec.revision == "TODO_PIN_ON_DAY_1" or is_pinned(spec.revision), spec.key


def test_main_experiment_refuses_unpinned_revision(tmp_path):
    registry_file = tmp_path / "models.yaml"
    registry_file.write_text(
        "default_model: a\nprimary_table_model: b\nmodels:\n"
        "  a: {hf_id: org/a, revision: TODO_PIN_ON_DAY_1, role: main}\n"
        "  b: {hf_id: org/b, revision: TODO_PIN_ON_DAY_1, role: primary_table_only}\n"
        f"  c: {{hf_id: org/c, revision: {SHA}, role: secondary}}\n",
        encoding="utf-8",
    )
    registry = load_registry(registry_file)
    with pytest.raises(UnpinnedModelError):
        resolve_model(registry=registry)
    with pytest.raises(UnpinnedModelError):
        resolve_model("b", primary_table=True, registry=registry)
    assert resolve_model("c", registry=registry).revision == SHA


def test_synthetic_run_may_use_unpinned_model():
    assert resolve_model(synthetic=True).key == "qwen2.5-coder-7b-instruct"


def test_32b_is_reserved_for_the_primary_table():
    with pytest.raises(ModelPolicyError):
        resolve_model("qwen2.5-coder-32b-instruct", synthetic=True)
    assert resolve_model(primary_table=True, synthetic=True).key == "qwen2.5-coder-32b-instruct"


def test_unknown_model_key():
    with pytest.raises(KeyError):
        resolve_model("nope", synthetic=True)


def test_local_weights_revision_marker(tmp_path):
    spec = ModelSpec("m", "org/m", SHA, 7.0, "main")
    assert local_weights_dir(spec, tmp_path) is None
    folder = tmp_path / "m"
    folder.mkdir()
    assert local_weights_dir(spec, tmp_path) == folder
    (folder / "REVISION").write_text("f" * 40)
    with pytest.raises(UnpinnedModelError):
        local_weights_dir(spec, tmp_path)
    (folder / "REVISION").write_text(SHA + "\n")
    assert local_weights_dir(spec, tmp_path) == folder
