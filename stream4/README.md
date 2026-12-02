# Stream 4: Learning from Errors

**RQ4.** Does a memory of past prediction errors improve accuracy on unseen repositories?

## Method

An episodic store (`memory.py`, SQLite) of past patches with the prediction made for each, the
real outcome and an error class (`true_positive`, `false_negative`, `false_positive`,
`true_negative`). A retrieval-augmented predictor looks up the most similar past episodes and
uses them when predicting a new patch. Memory is filled from **train repositories only**;
evaluation is on unseen validation/held-out repositories, which keeps the held-out split free of
leakage.

Embeddings: sentence-transformers; search: FAISS (`use_faiss=True`) or exact NumPy cosine. Both
real embedders are untested here; the dry run uses a dependency-free hashing embedder.

## Memory modes (baselines and ablations)

| Mode | What the predictor may retrieve | Status |
| --- | --- | --- |
| `none` | nothing (pre-memory baseline) | implemented |
| `full` | all episodes | implemented |
| `errors_only` | only episodes whose prediction was wrong (ablation) | implemented |
| `successes_only` | only episodes whose prediction was right (baseline) | implemented |
| `shuffled` | all episodes with outcomes permuted (baseline) | implemented |

The predictor that consumes the retrieved episodes is a **toy residual correction** in the dry
run. The real one (an LLM prompted with the retrieved episodes, through `common.llm.CachedLLM`)
is a **TODO**, as are the sentence-transformers + FAISS retrieval run and the error-class
taxonomy beyond the four confusion-matrix classes.

## Primary output

Held-out accuracy and calibration (Brier, ECE) before and after memory, plus the ablation table
over the modes above (95% bootstrap CIs).

## Run

```bash
python -m stream4.run --config configs/stream4.yaml --out outputs/stream4 --seed 0
```

Synthetic dry run today (`"synthetic": true`); the figure *no memory vs full memory* and the mode
ablation are written to `figures/`. On Kaggle: `notebooks/stream4_learning_from_errors.ipynb`.
