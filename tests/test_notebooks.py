"""Notebooks must be valid, output-free, in sync with their generator, and not leak tokens."""

import ast
import json
from pathlib import Path

import pytest

from tools.build_notebooks import STREAMS, render_all

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
EXPECTED = ["00_setup_and_smoke_test.ipynb"] + [f"{v[0]}.ipynb" for v in STREAMS.values()]


def load(name):
    return json.loads((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))


def test_expected_notebooks_exist():
    assert sorted(p.name for p in NOTEBOOK_DIR.glob("*.ipynb")) == sorted(EXPECTED)


def test_committed_notebooks_match_the_generator():
    for name, text in render_all().items():
        assert (NOTEBOOK_DIR / name).read_text(encoding="utf-8") == text, (
            f"{name} is out of date; run: python -m tools.build_notebooks"
        )


@pytest.mark.parametrize("name", EXPECTED)
def test_notebook_is_valid_and_has_no_stored_output(name):
    nb = load(name)
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))  # every code cell is valid Python
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


@pytest.mark.parametrize("name", EXPECTED)
def test_setup_cell_clones_safely_and_last_code_cell_zips(name):
    nb = load(name)
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    setup = code[0]
    assert "KAGGLE_KERNEL_RUN_TYPE" in setup and "kaggle_secrets" in setup
    assert "GITHUB_TOKEN" in setup and "http.extraheader" in setup
    assert "@github.com" not in setup  # the token must not be embedded in a URL
    assert "print(token" not in setup and "print(_token" not in setup
    assert "requirements/kaggle.txt" in code[1]
    last = nb["cells"][-1]  # the notebook must END with the cell that zips the results
    assert last["cell_type"] == "code" and "zip_outputs" in "".join(last["source"])


def test_smoke_test_uses_a_throwaway_directory_so_reruns_pass():
    code = "".join(
        "".join(c["source"])
        for c in load("00_setup_and_smoke_test.ipynb")["cells"]
        if c["cell_type"] == "code"
    )
    assert "tempfile.mkdtemp" in code
    assert "computed == [0, 1, 2, 3, 4]" in code


def test_stream_notebooks_call_their_own_stream_only():
    for stream, (filename, _) in STREAMS.items():
        source = "".join(
            "".join(c["source"])
            for c in load(f"{filename}.ipynb")["cells"]
            if c["cell_type"] == "code"
        )
        assert f'STREAM = "{stream}"' in source
        others = [s for s in STREAMS if s != stream]
        assert not any(f'"{other}"' in source for other in others)
