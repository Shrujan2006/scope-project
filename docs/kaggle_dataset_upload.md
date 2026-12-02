# Packaging `data/` as a Kaggle Dataset

Kaggle notebooks cannot run Docker, so labels are generated elsewhere
([tools/label_generation](../tools/label_generation/README.md)) and uploaded once as a Dataset
that every notebook attaches read-only.

## 1. Freeze

```bash
python -m tools.freeze_manifest data/ --protocol-version <version> --container-digest <image digest>
```

This writes `data/manifest.json` with a SHA-256 for every file. Do not edit any file afterwards;
if something must change, regenerate the manifest and publish a new dataset version.

## 2. Describe the dataset

Create `data/dataset-metadata.json` (it is not part of the manifest):

```json
{
  "title": "SCOPE frozen data",
  "id": "<your-kaggle-username>/scope-frozen-data",
  "licenses": [{ "name": "other" }]
}
```

Pick the license after checking the licenses of the source benchmark and of every research
repository included; `other` is only a placeholder.

## 3. Upload (private by default)

```bash
pip install kaggle          # then authenticate as described in Kaggle's API documentation
kaggle datasets create -p data/ --dir-mode zip
# later changes:
kaggle datasets version -p data/ -m "describe the change" --dir-mode zip
```

You can also use the web UI (*Datasets > New Dataset*) and drag the folder in.

## 4. Attach it to a notebook

*Add Data* in the notebook, search for the dataset and add it. It appears under
`/kaggle/input/`. You do not need to configure a path: `common.env.find_frozen_data_dir()` looks
for a mounted dataset whose `manifest.json` has `"project": "scope"`, and
`common.data.load_frozen_data()` verifies every hash before a stream reads anything.

## Model weights (optional)

If you pre-download weights instead of pulling them from the Hub in every session, upload them as
a second Dataset with one folder per model, named after the key in `configs/models.yaml`, and put
the commit SHA in a text file `REVISION` inside each folder. `common.models.local_weights_dir`
refuses weights whose `REVISION` differs from the pinned revision. Point `SCOPE_MODELS_DIR` at
the mount.

## Small datasets

If `data/` is small, you can commit it to the repository instead (remove the `data/*.parquet`
style ignores that apply, and keep `manifest.json`). The code finds it in `data/` without
configuration.
