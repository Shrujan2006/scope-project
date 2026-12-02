# Running SCOPE on Kaggle

## One-time setup

1. **Repository access.** The repository is public, so no token is needed to clone it and you
   can skip steps 1-2. If it is ever made private again, a Kaggle notebook needs a GitHub token
   to clone it: create a *fine-grained personal access token* restricted to this one repository
   with **Contents: Read-only** (add Read and write only if you want to push results back).
2. **Store it as a Kaggle Secret.** In a notebook: *Add-ons > Secrets > Add secret*, label
   `GITHUB_TOKEN`, value = the token. Tick the secret for each notebook that needs it.
3. **Turn Internet on** in the notebook settings (needed to clone and to download models).
4. **Attach the frozen data** (*Add Data*) once it exists; see
   [kaggle_dataset_upload.md](kaggle_dataset_upload.md). Not needed for the synthetic smoke test.


## What the notebooks do

Every notebook starts with the same cell: on Kaggle it clones the repository into
`/kaggle/working/scope-project` (or pulls if it is already there), then installs
`requirements/kaggle.txt`. The token travels in an HTTP header for that one `git` command, so it
is not stored in `.git/config`, not part of the remote URL, and not printed. Off Kaggle the
notebook uses the checkout it lives in.

Start with `notebooks/00_setup_and_smoke_test.ipynb`: it runs on CPU, so it costs no GPU quota.

## Paths

| What | Kaggle | Local |
| --- | --- | --- |
| Frozen data, labels, splits | `/kaggle/input/<dataset>/` (read-only) | `data/` or `SCOPE_DATA_DIR` |
| Model weights (optional) | `/kaggle/input/...` or `SCOPE_MODELS_DIR` | `models/` |
| Outputs | `/kaggle/working/outputs/<stream>/` | `outputs/<stream>/` |
| LLM cache and checkpoints | `/kaggle/working/cache/`, `outputs/<stream>/checkpoints/` | `.cache/` |

All set in `common/env.py`; every location can be overridden with `SCOPE_DATA_DIR`,
`SCOPE_OUTPUT_DIR`, `SCOPE_CACHE_DIR`, `SCOPE_MODELS_DIR`.

## GPUs and precision

Kaggle offers T4 x2 (16 GB each) or P100 (16 GB). Neither supports bf16, so models run in
**fp16** (`common.env.choose_dtype` picks `bfloat16` only when every GPU has compute capability
8.0 or higher). Hardware notes in `configs/models.yaml` are expectations, not measurements:

* A 7B model in fp16 is about 15 GB of weights, which is tight on one 16 GB card; use 4-bit
  (bitsandbytes) on one T4, or split fp16 over two T4s.
* 14B: 4-bit on one T4.
* 32B (primary table only): probably 4-bit across two T4s, or run off Kaggle.
* gpt-oss-20b: its MXFP4 weights may not run on a T4. Treat it as optional.

Inference backends (`common/llm.py`): `TransformersBackend` (fp16 or 4-bit), `VLLMBackend`
(optional; see the notes in `requirements/kaggle.txt`), and a llama.cpp fallback for a 7B model
on one T4. The two GPU backends have not been run on a GPU yet.

## Surviving session resets and weekly quotas

* Every LLM call goes through `common.llm.CachedLLM`, a disk cache keyed by (model, pinned
  revision, prompt hash, parameters). A repeated call never reaches the GPU.
* Loops write one JSON line per finished item (`common.cache.Checkpoint`); a restarted notebook
  skips what is already done. A half-written last line from a killed session is ignored.
* `CachedLLM(max_calls=N)` enforces the per-method call budget; cache hits are free.
* `/kaggle/working` is wiped when the session ends. To keep the cache and checkpoints: **Save
  Version** (Save & Run All). Then add that notebook's output as an input to the next session
  and set `RESTORE_FROM = "/kaggle/input/<that-notebook>"` in step 3; `restore_previous_session`
  copies the earlier `outputs/` and `cache/` back without overwriting anything.

## Getting results out

Each stream notebook ends by zipping `results.json`, `method_note.md` and `figures/` into
`/kaggle/working/<stream>_results.zip`.

* **Download** it from the notebook's *Output* tab after *Save Version*.
* **Keep it as a Dataset:** *Output > New Dataset*, or
  `kaggle datasets create -p <folder>`.
* **Commit it to the repository** (needs a token with write access):

  ```bash
  git clone https://github.com/ShubhaNandanTY/scope-project.git && cd scope-project
  unzip ~/Downloads/stream1_results.zip -d stream1/results/run-001
  git add stream1/results && git commit -m "Stream 1: run 001" && git push
  ```

Only commit results from `mode: real` runs. Synthetic dry-run output is marked
`"synthetic": true` and must not be reported.
