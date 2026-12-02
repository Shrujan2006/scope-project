# Stream 3: Selective Verification

**Question.** At a fixed test budget, does ranking tests by information gain catch more failures?

## Method

Rank the tests of a repository by expected information gain across competing predictions of what
the patch breaks, execute only the top *k*, and check whether a failure shows up. `k` is
{1, 5, 10, 20} (`configs/protocol.yaml`). Executions are counted against the fixed per-method
test-execution budget.

**Detection rate at k** = the share of failing patches (patches with at least one regression)
for which at least one truly failing test is among the first *k* executed tests
(`common.metrics.detected_at_k`). `detections_per_test_run` divides it by *k*.

## Baselines

| Ranker | Status |
| --- | --- |
| `full_suite` | implemented |
| `random_k` | implemented |
| `coverage_k` (tests covering the changed symbols first) | implemented |
| `recent_failed_k` (most recently failed first) | implemented |
| `info_gain_k` | **TODO** |

On the synthetic generator the coverage data are toy values; the real coverage map is produced by
the label-generation step (`tools/label_generation`, coverage extraction is still a TODO there).

## Primary output

Failure-detection rate per test run at k = {1, 5, 10, 20} per ranker, with 95% bootstrap CIs
over patches, and the detection-vs-k figure.

## Run

```bash
python -m stream3.run --config configs/stream3.yaml --out outputs/stream3 --seed 0 --limit 40
```

Synthetic dry run today (`"synthetic": true`). On Kaggle:
`notebooks/stream3_selective_verification.ipynb`.
