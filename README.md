# SCOPE

Code for the SCOPE workshop paper (lead: Shubhanandan). Four independent experiments share one
frozen protocol and one record format, and are written to run on **Kaggle notebooks** as well as
locally.

> **Status: scaffold.** The structure, shared schema, metrics, caching, model pinning, Kaggle
> notebooks and tests are in place. The research methods themselves are still `TODO`, and no
> real results exist yet. Every run today is a **synthetic dry run** on toy data, marked
> `"synthetic": true` in its `results.json`; those numbers only prove the pipeline works and must
> never be reported.

## The idea

**Headline claim.** Structured consequence prediction with calibrated deferral decides when a
coding agent should *act*, *investigate* or *escalate to a human* better than LLM self-review,
using only open-weight models. The full plan, venue strategy and risk matrix are in
[docs/PLAN.md](docs/PLAN.md). The full seven-layer system, sandbox guardrails and continual
learning are long-term vision, not paper contributions.

### Frozen shared protocol

| | |
| --- | --- |
| Data | SWE-bench Verified subset (fixed task IDs) + 3-5 public research repositories |
| Labels | Per-commit test outcomes from runs in a **pinned container** (ground truth for all streams) |
| Models | 2-3 open-weight code models, exact revisions pinned (`configs/models.yaml`); 7B for main experiments, 32B only for the primary table |
| Budget | Fixed GPU hours and a fixed maximum number of test executions per method |
| Metrics | Accuracy, F1, Brier, ECE, dangerous-change recall, false-deferral rate; 95% bootstrap CIs, fixed seeds |
| Splits | Fixed train / validation / held-out **repositories** |
| Records | JSON prediction schema: `changed_symbols`, `affected_components`, `test_forecast` (`common/schema.py`) |

The values live in [`configs/protocol.yaml`](configs/protocol.yaml); open decisions are `null`.

### The four streams

| Stream | Question | Folder |
| --- | --- | --- |
| 1 Consequence Prediction | Do structured predictions beat self-review at forecasting test failures? | [`stream1/`](stream1/README.md) |
| 2 Calibrated Deferral | Does risk/uncertainty deferral beat token-likelihood thresholds? | [`stream2/`](stream2/README.md) |
| 3 Selective Verification | At a fixed test budget, does information-gain ranking catch more failures? | [`stream3/`](stream3/README.md) |
| 4 Learning from Errors | Does a memory of past errors help on unseen repositories? | [`stream4/`](stream4/README.md) |

Each stream produces `results.json`, `method_note.md` and `figures/`. **Streams never import each
other** (enforced by `tests/test_no_cross_imports.py`); they may import only `common/` and
third-party libraries.

## Repository layout

```
data/            frozen task lists, test labels and splits (see data/README.md)
common/          record schema, metrics, env/paths, LLM cache, model pinning, run scaffolding
  schema.py      PredictionRecord / LabelRecord, JSONL helpers, observed|inferred edge tags
  metrics.py     accuracy, F1, Brier, ECE, dangerous-change recall, false-deferral rate, bootstrap CIs
  env.py         Kaggle/local detection, paths, GPU + dtype, seeds
  cache.py       LLM response cache and resumable checkpoints (JSONL on disk)
  llm.py         CachedLLM: every model call goes through the cache and the call budget
  models.py      loads configs/models.yaml, refuses unpinned revisions
stream1/ ... stream4/   one folder per workstream (README.md, run.py, methods)
notebooks/       00_setup_and_smoke_test + one notebook per stream (thin, no stored outputs)
configs/         protocol.yaml, models.yaml, stream1-4.yaml
requirements/    kaggle.txt (extras only), base.txt (CPU), dev.txt, ci.txt
tools/           label generation (Docker, off Kaggle), manifest freezing, model pinning, notebook builder
docs/            PLAN.md, kaggle_workflow.md, kaggle_dataset_upload.md
paper/           LaTeX skeleton (Overleaf-compatible)
tests/           pytest suite (CPU only)
```

## Run on Kaggle

1. **Settings:** Accelerator *GPU T4 x2* (or P100) for real runs; none is needed for the smoke
   test. Turn **Internet ON**.
2. **Private repository?** Add your GitHub token as a Kaggle Secret: *Add-ons > Secrets >* label
   `GITHUB_TOKEN`. Use a fine-grained token limited to this repository with *Contents: read-only*.
   (Not needed if the repository is public.)
3. Upload or import `notebooks/00_setup_and_smoke_test.ipynb` (*File > Import Notebook* from
   GitHub or upload) and **Run All**. It clones the repo into `/kaggle/working/scope-project`,
   installs `requirements/kaggle.txt`, reports the GPU and dtype, and runs all four streams on
   synthetic data on CPU. Do this first, before spending GPU quota.
4. Then open a stream notebook (e.g. `stream1_consequence_prediction.ipynb`). Each one ends by
   zipping its outputs to `/kaggle/working/<stream>_results.zip`.

Details: [docs/kaggle_workflow.md](docs/kaggle_workflow.md): paths, T4/P100 precision (fp16, no
bf16), 4-bit loading, surviving session resets and weekly quotas, getting results out.

### Docker cannot run on Kaggle: labels are made elsewhere

The ground-truth labels come from per-commit test runs inside a pinned container (Docker +
pytest + coverage.py + pytest-xdist). Kaggle notebooks have no Docker daemon, so:

* label generation runs **off Kaggle**: your machine, a university cluster, or GitHub
  Actions/Codespaces (`tools/label_generation/`);
* the frozen task list, labels and splits are then uploaded as a **Kaggle Dataset** (or committed
  to `data/` if small): [docs/kaggle_dataset_upload.md](docs/kaggle_dataset_upload.md);
* the streams on Kaggle only **read** that frozen data (`common.data`), never needing Docker.

### Surviving session resets

* Every LLM call goes through `common.llm.CachedLLM`, a disk cache keyed by (model, pinned
  revision, prompt hash, parameters).
* Loops checkpoint one JSON line per finished item and continue where they stopped.
* To keep the cache and checkpoints across sessions: *Save Version*, add that notebook's output
  as an input, and set `RESTORE_FROM` in the notebook.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/base.txt -r requirements/dev.txt
pytest && ruff check .
python -m stream1.run --out outputs/stream1 --limit 20      # synthetic dry run, CPU
```

Lighter CPU-only set for tests: `pip install -r requirements/ci.txt`.

## Models

`configs/models.yaml` lists Qwen2.5-Coder (7B, 14B, 32B), DeepSeek-Coder 6.7B and gpt-oss-20b.
Every `revision` is `TODO_PIN_ON_DAY_1`; `common.models` refuses to run a main experiment on an
unpinned model (dry runs are exempt). Pin them once with `python tools/pin_models.py --write` and
commit. Main experiments default to the 7B variant; the 32B model is reserved for the primary
table. The hardware notes there are expectations, not measurements.

## What is and is not verified

* Verified on CPU: schema, metrics (hand-checkable cases), cache and checkpoint resume, model
  pinning policy, cross-import rule, notebook validity, all four synthetic dry runs, the
  smoke-test notebook end to end.
* **Not verified:** the Kaggle clone with a real token, `pip install -r requirements/kaggle.txt`
  on the live Kaggle image, the `TransformersBackend` / `VLLMBackend` on a GPU, the
  sentence-transformers and FAISS paths, and the Docker label pipeline against a real
  repository.

## Access

The GitHub repository is public, so anyone can clone it and no token is needed to run the
notebooks. Contributors fork it and open pull requests; add run results as a new folder under
`stream*/results/` (real runs only; synthetic dry-run output is marked and must not be shared).
To make it private again:

```bash
gh repo edit --visibility private --accept-visibility-change-consequences
```

## License

MIT, see [LICENSE](LICENSE).
