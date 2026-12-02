# data/: frozen task lists, labels and splits

Everything here is **frozen on Day 1** and shared read-only by all four streams. Nothing has been
generated yet: this folder holds only this description.

Streams on Kaggle never build these files. The labels come from test runs inside a pinned Docker
container, and Kaggle notebooks cannot run Docker, so the files are produced elsewhere
(`tools/label_generation/`) and then either committed here (if small) or uploaded as a Kaggle
Dataset (`docs/kaggle_dataset_upload.md`).

## Layout

```
data/
  manifest.json      project, protocol version, container digest, SHA-256 of every file
  tasks.jsonl        the frozen task list, one task per line
  splits.json        {"train": [repos], "val": [repos], "heldout": [repos]}
  labels/<repo>.jsonl  one LabelRecord per line (see common/schema.py)
  patches/<task_id>.diff   optional: the patch each task evaluates
```

### `tasks.jsonl`

```json
{"task_id": "...", "repo": "org/name", "base_commit": "<sha>", "split": "train", "patch_file": "patches/<task_id>.diff"}
```

The task IDs are the fixed SWE-bench Verified subset plus the 3-5 research repositories chosen
on Day 1. `split` is assigned **per repository**, never per task, so a held-out repository never
appears in training or memory.

### `labels/*.jsonl`

One `LabelRecord` per task (`common/schema.py`):

| Field | Meaning |
| --- | --- |
| `tests` | stable (non-flaky) test IDs that were run |
| `regressions` | tests that pass on the base commit and fail with the patch |
| `flaky_tests` | tests dropped because repeated runs disagreed |
| `label_noise_rate` | `flaky / (stable + flaky)`, reported in the paper |

A patch is **dangerous** when `regressions` is non-empty.

### `manifest.json`

Written by `python -m tools.freeze_manifest data/`. `common.data.load_frozen_data` recomputes
every hash on load and refuses data that does not match, so a Kaggle run can prove it used the
frozen inputs.

## Where the code looks for it

`common.env.find_frozen_data_dir()`: `SCOPE_DATA_DIR`, else a mounted Kaggle Dataset whose
`manifest.json` says `"project": "scope"`, else this folder.
