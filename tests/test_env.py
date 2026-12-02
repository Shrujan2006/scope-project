import json
from pathlib import Path

from common.env import (
    GPUInfo,
    choose_dtype,
    find_frozen_data_dir,
    get_paths,
    is_kaggle,
    set_seeds,
)


def test_is_kaggle_detection():
    assert is_kaggle({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, exists=lambda p: False)
    assert is_kaggle({}, exists=lambda p: p == "/kaggle")
    assert not is_kaggle({}, exists=lambda p: False)


def test_local_paths_live_in_the_checkout(tmp_path):
    paths = get_paths(environ={}, on_kaggle=False, root=tmp_path)
    assert paths.outputs_dir == tmp_path / "outputs"
    assert paths.cache_dir == tmp_path / ".cache"
    assert paths.data_dir == tmp_path / "data"
    assert not paths.on_kaggle


def test_kaggle_paths(tmp_path):
    kaggle_input, working = tmp_path / "input", tmp_path / "working"
    kaggle_input.mkdir()
    paths = get_paths(
        environ={},
        on_kaggle=True,
        kaggle_input=kaggle_input,
        kaggle_working=working,
        root=tmp_path / "repo",
    )
    assert paths.outputs_dir == working / "outputs"
    assert paths.cache_dir == working / "cache"
    assert paths.stream_output_dir("stream2") == working / "outputs" / "stream2"
    assert paths.data_dir == tmp_path / "repo" / "data"  # no dataset attached: falls back


def test_environment_variables_override_everything(tmp_path):
    env = {
        "SCOPE_DATA_DIR": str(tmp_path / "d"),
        "SCOPE_OUTPUT_DIR": str(tmp_path / "o"),
        "SCOPE_CACHE_DIR": str(tmp_path / "c"),
        "SCOPE_MODELS_DIR": str(tmp_path / "m"),
    }
    paths = get_paths(environ=env, on_kaggle=False, root=tmp_path)
    assert (paths.data_dir, paths.outputs_dir, paths.cache_dir, paths.models_dir) == (
        tmp_path / "d",
        tmp_path / "o",
        tmp_path / "c",
        tmp_path / "m",
    )


def test_frozen_dataset_is_found_even_when_nested(tmp_path):
    kaggle_input = tmp_path / "input"
    nested = kaggle_input / "datasets" / "someone" / "any-slug-name"
    nested.mkdir(parents=True)
    other = kaggle_input / "other-data"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps({"project": "something-else"}))
    (nested / "manifest.json").write_text(json.dumps({"project": "scope"}))
    found = find_frozen_data_dir({}, kaggle_input=kaggle_input, on_kaggle=True, root=tmp_path)
    assert found == nested


def test_frozen_dataset_by_slug(tmp_path):
    kaggle_input = tmp_path / "input"
    direct = kaggle_input / "scope-frozen-data"
    direct.mkdir(parents=True)
    (direct / "manifest.json").write_text("{}")
    assert find_frozen_data_dir({}, kaggle_input, True, tmp_path) == direct


def test_dtype_choice_matches_kaggle_gpus():
    assert choose_dtype(GPUInfo()) == "float32"
    t4 = GPUInfo(count=2, compute_capability=[(7, 5), (7, 5)])
    p100 = GPUInfo(count=1, compute_capability=[(6, 0)])
    a100 = GPUInfo(count=1, compute_capability=[(8, 0)])
    mixed = GPUInfo(count=2, compute_capability=[(8, 0), (7, 5)])
    unknown = GPUInfo(count=1)
    assert choose_dtype(t4) == "float16"  # T4 has no bf16
    assert choose_dtype(p100) == "float16"
    assert choose_dtype(a100) == "bfloat16"
    assert choose_dtype(mixed) == "float16"
    assert choose_dtype(unknown) == "float16"


def test_set_seeds_makes_numpy_reproducible():
    import numpy as np

    set_seeds(123)
    a = np.random.rand(3)
    set_seeds(123)
    b = np.random.rand(3)
    assert (a == b).all()


def test_repo_root_contains_this_package():
    from common.env import repo_root

    assert (Path(repo_root()) / "common" / "env.py").exists()
