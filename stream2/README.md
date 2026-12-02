# Stream 2: Calibrated Deferral

**RQ3.** Does risk/uncertainty deferral outperform token-likelihood thresholds on critical tasks?

## Method

Replay recorded agent decisions. For each decision compute a risk score; the agent *defers*
(investigates or escalates to a human) when risk is at or above a threshold. Sweeping the
threshold gives the curve of dangerous-change recall against false-deferral rate. Signals:

* token likelihood (the baseline, with its known token-position bias),
* the model's stated self-confidence,
* ensemble disagreement over several sampled forecasts,
* graph risk (size and observed/inferred mix of the affected dependency subgraph),
* a composite of the above.

Stream 2 never imports Stream 1. If it needs predictions it uses its own basic predictor or
reads the frozen shared labels (`common.data`).

## Baseline

Token-likelihood thresholding.

| Signal | Status |
| --- | --- |
| `token_likelihood` (baseline) | implemented on the synthetic generator only |
| `self_confidence` | implemented on the synthetic generator only |
| `ensemble_disagreement` | **TODO** |
| `graph_risk` | **TODO** |
| `composite_risk` | **TODO** |

The real token log-probabilities come from `common.llm.LLMResponse.token_logprobs`; reading them
from replayed decisions is part of the TODO real-mode pipeline.

## Primary output

Dangerous-change recall vs false-deferral-rate curves per signal, the area under each curve, and
ECE (95% bootstrap CIs).

## Run

```bash
python -m stream2.run --config configs/stream2.yaml --out outputs/stream2 --seed 0 --limit 40
```

Synthetic dry run today (`"synthetic": true`); see the Stream 1 README for the real-mode
behaviour. On Kaggle: `notebooks/stream2_calibrated_deferral.ipynb`.
