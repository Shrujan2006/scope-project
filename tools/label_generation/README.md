# Label generation (off Kaggle)

Ground-truth labels come from running each repository's tests inside a pinned container, once
on the base commit and once with the patch applied. **Kaggle notebooks cannot run Docker**
(there is no Docker daemon), so this step runs somewhere else:

| Where | Notes |
| --- | --- |
| Your own machine | Simplest. Docker Desktop or Docker Engine. |
| University cluster | Use Apptainer/Singularity if Docker is not allowed; the same JUnit parsing applies. |
| GitHub Actions / Codespaces | Hosted runners ship Docker. Good for a one-off run of a few repositories. |

The streams on Kaggle only **read** the frozen result: `data/` uploaded as a Kaggle Dataset
(see [docs/kaggle_dataset_upload.md](../../docs/kaggle_dataset_upload.md)).

## Procedure

1. Build the image from [Dockerfile](Dockerfile) with the base image pinned by digest and
   record the final image digest in `configs/protocol.yaml`.
2. Write the frozen task list `data/tasks.jsonl` (see [data/README.md](../../data/README.md)).
3. Plan the run (no Docker call):
   `python -m tools.label_generation.generate_labels --image <name>@sha256:<digest> --repeats 5`
4. Run it with `--execute` (needs the TODO in `execute_task` finished).
5. Freeze: `python -m tools.freeze_manifest data/` writes `data/manifest.json` with a SHA-256
   for every file. Upload `data/` as a Kaggle Dataset.

## Method

* `pytest -n auto` (pytest-xdist) for speed; `pytest-cov` / coverage.py for per-test coverage.
* Each condition (base commit, patched) is run `--repeats` times (default 5, minimum 2).
* A test whose outcome differs between repeats is **flaky**: it is removed from the labels and
  counted. The label-noise rate `flaky / (stable + flaky)` is stored in every `LabelRecord`
  and must be reported in the paper.
* A **regression** is a stable test that passes before the patch and fails after it. A patch is
  *dangerous* when it has at least one regression.

## Status

Implemented and unit-tested without Docker: JUnit parsing, aggregation, flaky filtering,
regression and noise-rate computation, `LabelRecord` construction, the `docker run` command.
Not implemented (marked `TODO`): repository checkout and patch application, per-test coverage
extraction, the batch loop. Nothing here has been run against a real repository yet.
