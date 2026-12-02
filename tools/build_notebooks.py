"""Generate the Kaggle notebooks in ``notebooks/`` from one set of cell templates.

    python -m tools.build_notebooks          # (re)write notebooks/*.ipynb

The notebooks stay thin on purpose: set up the environment, call the code in the stream folder,
save and zip the outputs. All logic lives in the repository. ``tests/test_notebooks.py`` checks
that the committed notebooks match this generator and contain no stored outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "ShubhaNandanTY/scope-project"
STREAMS = {
    "stream1": ("stream1_consequence_prediction", "Stream 1 - Consequence Prediction"),
    "stream2": ("stream2_calibrated_deferral", "Stream 2 - Calibrated Deferral"),
    "stream3": ("stream3_selective_verification", "Stream 3 - Selective Verification"),
    "stream4": ("stream4_learning_from_errors", "Stream 4 - Learning from Errors"),
}

SETUP_CODE = '''\
# --- 1. Get the code: clone on Kaggle, use this checkout everywhere else -----------------------
import base64
import os
import subprocess
import sys
from pathlib import Path

REPO = "__REPO__"  # GitHub owner/name
BRANCH = "main"
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.exists("/kaggle")


def _token():
    """GitHub token for a private repo: Kaggle Secret GITHUB_TOKEN, else the environment."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        return os.environ.get("GITHUB_TOKEN")


def _git(*args):
    """Run git. The token goes in an HTTP header for this one command, so it is never written
    into .git/config and never appears in the output saved with the notebook."""
    token = _token()
    cmd = ["git"]
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        cmd += ["-c", f"http.extraheader=AUTHORIZATION: basic {basic}"]
    result = subprocess.run(cmd + list(args), capture_output=True, text=True)
    if result.returncode != 0:
        message = (result.stderr or "").replace(token or "\\0", "***").strip()
        raise RuntimeError(
            f"git {args[0]} failed: {message}\\n"
            "On Kaggle: turn Internet ON (Settings) and attach the GITHUB_TOKEN secret "
            "(Add-ons > Secrets) if the repository is private."
        )
    return result.stdout


if ON_KAGGLE:
    REPO_DIR = Path("/kaggle/working/scope-project")
    if (REPO_DIR / ".git").exists():
        _git("-C", str(REPO_DIR), "pull", "--ff-only", "origin", BRANCH)
    else:
        _git("clone", "--depth", "1", "--branch", BRANCH, f"https://github.com/{REPO}.git", str(REPO_DIR))
else:
    REPO_DIR = Path.cwd().resolve()
    if not (REPO_DIR / "common").is_dir():  # notebooks/ sits one level below the repository root
        REPO_DIR = REPO_DIR.parent
assert (REPO_DIR / "common" / "env.py").exists(), f"repository not found at {REPO_DIR}"
sys.path.insert(0, str(REPO_DIR))
os.chdir(REPO_DIR)
print("repository:", REPO_DIR)
'''

INSTALL_CODE = """\
# --- 2. Dependencies (only what Kaggle does not already ship) ----------------------------------
# Locally, install once with:  pip install -r requirements/base.txt
if ON_KAGGLE:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements/kaggle.txt")],
        check=True,
    )
"""

ENV_CODE = """\
# --- 3. Environment, seeds, paths --------------------------------------------------------------
import json

from common import env
from common.outputs import restore_previous_session

SEED = __SEED__
RESTORE_FROM = None  # e.g. "/kaggle/input/<earlier-notebook>" to continue an interrupted session

paths = env.get_paths().ensure()
env.set_seeds(SEED)
print(json.dumps(env.describe_environment(paths), indent=2))
if RESTORE_FROM:
    print("restored files:", restore_previous_session(RESTORE_FROM, paths.outputs_dir, paths.cache_dir))
"""

RUN_CODE = """\
# --- 4. Run the stream -------------------------------------------------------------------------
import importlib

STREAM = "__STREAM__"
LIMIT = None  # e.g. 20 for a quick check
MODE = "synthetic"  # "real" needs frozen data attached as a Dataset and pinned models (see README)

out_dir = paths.stream_output_dir(STREAM)
argv = ["--config", f"configs/{STREAM}.yaml", "--out", str(out_dir), "--seed", str(SEED), "--mode", MODE]
if LIMIT:
    argv += ["--limit", str(LIMIT)]
exit_code = importlib.import_module(f"{STREAM}.run").main(argv)
assert exit_code == 0, "the run stopped early; read the message above"
"""

SHOW_CODE = """\
# --- 5. Look at the results --------------------------------------------------------------------
from IPython.display import Image, Markdown, display

results = json.loads((out_dir / "results.json").read_text())
print("synthetic:", results["synthetic"])
print(results.get("warning", ""))
print(json.dumps(results["methods_status"], indent=2))
for figure in sorted((out_dir / "figures").glob("*.png")):
    display(Image(filename=str(figure)))
display(Markdown((out_dir / "method_note.md").read_text()))
"""

ZIP_CODE = """\
# --- 6. Zip the results for download -----------------------------------------------------------
from pathlib import Path

from common.outputs import zip_outputs

zip_dir = Path("/kaggle/working") if ON_KAGGLE else paths.outputs_dir
zip_path = zip_outputs(out_dir, zip_dir / f"{STREAM}_results.zip")
print("results archive:", zip_path)
"""

CLOSING_MD = """\
**Keeping the results.** Kaggle wipes `/kaggle/working` when the session ends. Either

* click **Save Version** (Save & Run All) and download the archive from the notebook's *Output*
  tab, then use *Output > New Dataset* to keep it as a Kaggle Dataset, or
* download the zip and commit `results.json`, `method_note.md` and `figures/` to the repository
  (see `docs/kaggle_workflow.md`).

To continue an interrupted run, add the earlier notebook's output as an input of the new session
and set `RESTORE_FROM` in step 3.
"""

SMOKE_CODE = """\
# --- 4. Smoke test: everything below runs on CPU in about a minute -----------------------------
import importlib
import tempfile

from common.cache import Checkpoint
from common.data import FrozenDataError, load_frozen_data
from common.llm import CachedLLM, MockBackend
from common.models import ModelSpec, load_registry

print("on Kaggle:", ON_KAGGLE, "| GitHub token available:", bool(_token()))

# Frozen data: absent is fine for the smoke test, required for real runs.
try:
    frozen = load_frozen_data(paths.data_dir)
    print(f"frozen data OK: {len(frozen.labels)} labels")
except FrozenDataError as exc:
    print("frozen data not attached (fine for the smoke test):", str(exc)[:90], "...")

# Models: report which revisions are pinned.
for key, spec in load_registry().models.items():
    print(f"{key:32s} {'pinned' if spec.pinned else 'NOT pinned (TODO_PIN_ON_DAY_1)'}")

# A throwaway folder, so this check gives the same answer on every run and never touches real caches.
scratch = Path(tempfile.mkdtemp(prefix="scope-smoke-"))

# LLM cache: the second pass must be answered entirely from disk.
spec = ModelSpec.synthetic()
llm = CachedLLM(spec, MockBackend(), scratch, synthetic=True)
for _ in range(2):
    for i in range(3):
        llm.generate(f"prompt {i}", temperature=0.0)
assert llm.stats["cache_hits"] == 3 and llm.stats["fresh_calls"] == 3, llm.stats
print("LLM cache:", llm.stats)

# Checkpointing: a rerun must skip finished items.
ckpt = Checkpoint(scratch / "loop.jsonl")
computed = []
ckpt.process(range(5), lambda i: (computed.append(i), {"v": i})[1], id_fn=str)
ckpt.process(range(5), lambda i: (computed.append(i), {"v": i})[1], id_fn=str)
assert computed == [0, 1, 2, 3, 4], computed  # the second pass computed nothing
print("checkpoint rows:", len(ckpt))

# All four streams, synthetic mode, tiny size.
for stream in ["stream1", "stream2", "stream3", "stream4"]:
    code = importlib.import_module(f"{stream}.run").main(
        ["--config", f"configs/{stream}.yaml", "--out", str(paths.stream_output_dir(stream)),
         "--seed", str(SEED), "--limit", "20", "--mode", "synthetic"]
    )
    assert code == 0, stream
    for name in ("results.json", "method_note.md", "figures"):
        assert (paths.stream_output_dir(stream) / name).exists(), (stream, name)
print("all four streams wrote results.json, method_note.md and figures/")
"""

SMOKE_ZIP_CODE = """\
# --- 5. Zip the smoke-test outputs -------------------------------------------------------------
from pathlib import Path

from common.outputs import zip_outputs

zip_dir = Path("/kaggle/working") if ON_KAGGLE else paths.outputs_dir
archives = [zip_outputs(paths.stream_output_dir(s), zip_dir / f"{s}_smoke.zip") for s in
            ["stream1", "stream2", "stream3", "stream4"]]
print([str(a) for a in archives])
"""


def _fill(template: str, **values: str) -> str:
    out = template.replace("__REPO__", REPO)
    for key, value in values.items():
        out = out.replace(f"__{key}__", value)
    return out


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text.rstrip("\n")),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def _intro(title: str, what: str) -> str:
    return (
        f"# {title}\n\n{what}\n\n"
        "**Kaggle settings:** Accelerator *GPU T4 x2* (or P100) for real runs, none is needed for "
        "the synthetic path; *Internet* ON; for a private repository attach your GitHub token under "
        "*Add-ons > Secrets* with the label `GITHUB_TOKEN`. T4 and P100 have no bf16, so models run "
        "in fp16.\n\n"
        "The notebook only sets up the environment and calls the code in the repository; "
        "outputs are written to `/kaggle/working/outputs/<stream>/`."
    )


def render_all() -> dict[str, str]:
    """Return ``{file name: JSON text}`` for every notebook."""
    notebooks: dict[str, dict] = {}
    notebooks["00_setup_and_smoke_test.ipynb"] = notebook(
        [
            md_cell(
                _intro(
                    "SCOPE - 00 Setup and smoke test",
                    "Run this first. It checks the clone, dependencies, GPU and paths, the LLM "
                    "cache and checkpointing, and runs all four streams on synthetic data (CPU). "
                    "Synthetic results are pipeline checks, not research results.",
                )
            ),
            code_cell(SETUP_CODE.replace("__REPO__", REPO)),
            code_cell(INSTALL_CODE),
            code_cell(_fill(ENV_CODE, SEED="0")),
            code_cell(SMOKE_CODE),
            md_cell(CLOSING_MD),
            code_cell(SMOKE_ZIP_CODE),
        ]
    )
    for stream, (filename, title) in STREAMS.items():
        notebooks[f"{filename}.ipynb"] = notebook(
            [
                md_cell(
                    _intro(
                        f"SCOPE - {title}",
                        f"Runs `python -m {stream}.run`. Until the real pipeline is implemented "
                        "(see the stream README) this produces a clearly marked synthetic dry run.",
                    )
                ),
                code_cell(SETUP_CODE.replace("__REPO__", REPO)),
                code_cell(INSTALL_CODE),
                code_cell(_fill(ENV_CODE, SEED="0")),
                code_cell(_fill(RUN_CODE, STREAM=stream)),
                code_cell(SHOW_CODE),
                md_cell(CLOSING_MD),
                code_cell(ZIP_CODE),
            ]
        )
    return {
        name: json.dumps(nb, indent=1, ensure_ascii=False) + "\n" for name, nb in notebooks.items()
    }


def main() -> int:
    target = Path(__file__).resolve().parents[1] / "notebooks"
    target.mkdir(exist_ok=True)
    for name, text in render_all().items():
        (target / name).write_text(text, encoding="utf-8")
        print("wrote", target / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
