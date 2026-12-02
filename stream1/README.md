# Stream 1: Consequence Prediction

**RQ1.** Do structured predictions beat LLM self-review at forecasting test failures after a
patch?

## Method

Predict, for a patch, the changed symbols, the affected components and the tests that will fail
(`common/schema.py`: `changed_symbols`, `affected_components`, `test_forecast`), with three
kinds of predictor:

1. **Graph**: AST + NetworkX dependency graph of the repository (`graph.py`), failure
   probabilities from dependency paths between changed symbols and tests.
2. **LLM forecast**: structured forecast from an open-weight model, through `common.llm.CachedLLM`.
3. **Hybrid**: graph features plus LLM forecast in a scikit-learn / XGBoost / LightGBM model.

### Edges are tagged `observed` or `inferred`

Every dependency edge, and every affected component derived from one, carries a provenance tag
(`common.schema.EDGE_PROVENANCE`):

* `observed`: read directly from code: an `import` of a repository module, a call to a function
  of the same module, a call to a name imported with an explicit `from x import name`.
* `inferred`: a heuristic: an attribute call `obj.meth()` linked to `meth` when exactly one other
  module defines it.

`graph.affected_by` propagates the tag: a dependent is `observed` only if every edge on the path
is observed. Report results with and without the inferred edges.

## Baselines

| Method | Status |
| --- | --- |
| `random` | implemented |
| `all_tests_affected` | implemented |
| `llm_self_review` | **TODO** |
| `graph` | **TODO** (graph construction and provenance tagging are implemented and tested) |
| `llm_forecast` | **TODO** |
| `hybrid` | **TODO** |

## Primary output

Prediction accuracy and F1 per method (95% bootstrap CIs, resampling whole patches) and
calibration plots (reliability diagrams, ECE, Brier score).

## Run

```bash
python -m stream1.run --config configs/stream1.yaml --out outputs/stream1 --seed 0 --limit 20
```

Writes `results.json`, `method_note.md`, `figures/` and `predictions.jsonl` to `--out`.
Today this is a **synthetic dry run** on toy data (`"synthetic": true`); its numbers only show
that the pipeline works. `--mode real` loads the frozen data, checks that the model is pinned and
then stops with a TODO. On Kaggle: `notebooks/stream1_consequence_prediction.ipynb`.

Imports allowed: `common` and third-party libraries only. Never another stream.
