# SCOPE: Workshop Paper Execution Plan

**Lead:** Shubhanandan  
**Date:** 28 Nov 2026  
**Architecture:** four independent workstreams (streams), one shared frozen protocol

> **Note on project scope.** The full seven-layer system, the sandboxed runtime guardrails and
> continual learning are the long-term vision. They are **not** contributions of the workshop
> paper. The paper claims only what the four streams below measure.

> **Literature checks.** Related work must be checked before any novelty claim is made. For
> example, SWE-Marathon has to be reviewed before it is cited. Every statement about prior work
> in this plan is a pointer to verify, not a verified fact.

## 1. Venue strategy and alignment

* The Singapore edition of AI4Research was held at AAAI-26 and has passed.
* AAAI-27 is in Montréal (16-23 Feb 2027; workshops 22-23 Feb). The general workshop
  submission deadline passed on 20 Nov 2026.
* **Actions**
  * Confirm whether an AI4Research @ AAAI-27 call for papers exists, or verify its absence
    (the AAAI-27 workshop lists seen so far show no AI4Research entry).
  * On confirmation, record the exact deadline, page limit, archival status and topic
    requirements here.
* **Fallback:** if there is no 2027 edition, move to an ICLR, ACL or NeurIPS workshop, or to a
  software-engineering venue such as LLM4Code. The experimental plan stays venue-agnostic.
* **Pitch adjustment:** re-align the focus toward *research code maintenance*, that is, agents
  that modify scientific or ML repositories while preserving strict reproducibility.

## 2. Research pitch and core contributions

**Headline claim.** Structured consequence prediction with calibrated deferral decides when a
coding agent should *act*, *investigate* or *escalate to a human* better than LLM self-review,
using only open-weight models.

**Motivation**

* arXiv 2606.27406 (JetBrains Research) reports that frontier and open models predict test
  outcomes, memory usage and runtime on SWE-bench Verified with modest accuracy and systematic
  calibration errors. Explicit trace-trained models such as CWM do not consistently outperform
  standard LLMs.
* *Debugging Code World Models* (arXiv 2602.07672) studies explicit program-state prediction
  but leaves repository-level consequences and action deferral unaddressed.

(Both are the plan's own references and still need to be read and cited from the source.)

**Contributions**

1. A benchmark protocol for repository-level consequence prediction, with empirical
   ground-truth labels from containerised test executions.
2. A predictor evaluation: graph-based, LLM-based and hybrid predictors against LLM
   self-review, under strictly matched compute budgets.
3. Calibrated deferral: composite risk and uncertainty signals defer high-impact decisions and
   overcome the token-position bias of simple likelihood thresholds.
4. Empirical error learning: does storing and retrieving past prediction errors improve
   performance on unseen repositories?

## 3. Shared ground protocol

All inputs are frozen on Day 1. Each member builds independently, with no cross-code
dependencies.

| Item | Decision |
| --- | --- |
| Data | SWE-bench Verified subset (fixed task IDs) plus 3-5 research repositories (public, reproducible, comparable to prior benchmarks) |
| Labels | Per-commit test outcomes from execution inside a pinned container; ground truth for all streams |
| Open models | 2-3 open-weight code models, small and large versions pinned; the same models across all streams |
| Budget | Fixed GPU compute hours and a fixed maximum number of test executions per method |
| Metrics | Accuracy, F1, Brier score, ECE, dangerous-change recall, false-deferral rate; uniform across sub-experiments |
| Splits | Fixed training / validation / held-out repositories (prevents leakage; required for Stream 4 generalisability) |
| Record format | Standardised JSON prediction schema (`changed_symbols`, `affected_components`, `test_forecast`) so results aggregate without code sharing |

In this repository these items live in `configs/protocol.yaml`, `configs/models.yaml`,
`common/schema.py` and `common/metrics.py`. Items still to be decided are marked `null`/`TODO`.

## 4. Four independent workstreams

Each workstream has its own repository folder, one standalone research question and an isolated
results file.

### Stream 1: Consequence Prediction

* **RQ1:** do structured predictions beat self-review at forecasting test failures after a patch?
* **Method:** AST and NetworkX dependency graphs, an LLM forecast, and a hybrid model.
* **Baselines:** LLM self-review, a random baseline, and the "all tests affected" heuristic.
* **Output:** prediction accuracy and F1 per method; calibration plots.

### Stream 2: Calibrated Deferral

* **RQ3:** does risk/uncertainty deferral outperform token-likelihood thresholds on critical
  tasks?
* **Method:** replay agent decisions; evaluate token likelihood, self-confidence, ensembles and
  graph risk.
* **Baseline:** token-likelihood thresholding.
* **Output:** dangerous-change recall against false-deferral curves; ECE.

### Stream 3: Selective Verification

* **Question:** at a fixed test budget, does ranking tests by information gain catch more
  failures?
* **Method:** rank tests by expected information gain across competing predictions; execute the
  top k.
* **Baselines:** full suite, random-k, coverage-based k, most-recently-failed k.
* **Output:** failure-detection rate per test run at k = {1, 5, 10, 20}.

### Stream 4: Learning from Errors

* **RQ4:** does a memory of past prediction errors improve accuracy on unseen repositories?
* **Method:** an episodic store of patches, predictions, outcomes and error classes, with a
  retrieval-augmented predictor (SQLite + sentence-transformers + FAISS).
* **Baselines:** no memory, memory of successes only, shuffled memory store.
* **Output:** held-out accuracy and calibration before and after memory; ablations.

### Execution protocol

* Zero cross-imports between streams. If Stream 2 needs prediction data it uses its own basic
  predictor or reads the frozen shared labels.
* Inputs are frozen on Day 1.
* Every stream produces a JSON result file, a method-summary note and generated figures.
* A stream that hits fatal issues is reported as a negative finding or omitted, without
  compromising the rest.

## 5. Technical stack (all open source or free tier)

| Area | Choice |
| --- | --- |
| Models | Qwen2.5-Coder (7B, 14B/32B), DeepSeek-Coder, gpt-oss-20b; exact versions pinned on Day 1; hosted on the Hugging Face Hub |
| Inference | vLLM (GPU), llama.cpp / Ollama (CPU), 4-bit quantisation, full disk caching of prompts and responses |
| Compute | Kaggle Notebooks, Colab free, university clusters (account for weekly GPU quotas and session resets) |
| Benchmarking | SWE-bench Verified harness plus 3-5 open research repositories; task IDs frozen on Day 1 |
| Repository analysis | Python `ast`, tree-sitter, NetworkX (edges tagged *observed* or *inferred*) |
| Static analysis | Ruff, Mypy/Pyright, Semgrep, run before expensive test runs |
| Containers | Docker Engine, pytest, coverage.py, pytest-xdist (essential for the label ground truth) |
| Predictors | scikit-learn, XGBoost, LightGBM |
| Memory | SQLite, sentence-transformers, FAISS |
| Evaluation | pandas, NumPy, SciPy, matplotlib; fixed seeds; 95% confidence intervals |
| Tracking | GitHub, MLflow / W&B free tier, Overleaf/LaTeX; a fenced workspace per stream |

## 6. Workshop paper outline

1. Introduction and motivation
2. Conceptual architecture (SCOPE vision diagram)
3. Experimental setup
4. Experimental results (four subsections, RQ1-RQ4)
5. Discussion (effective mechanisms, negative results, unverified assumptions)
6. Limitations and future directions

A LaTeX skeleton following this outline is in `paper/` (Overleaf-compatible; no venue style file
yet because the venue is unconfirmed).

## 7. Risk mitigation

| Risk | Mitigation |
| --- | --- |
| Label noise (flaky tests) | Filter non-deterministic tests; report label-noise rates |
| Weak model signals (open models near chance) | Report as empirical observations; benchmark against arXiv 2606.27406 |
| Stream delay | Submit with the remaining three streams |
| Compute constraints (free GPU quotas) | Standardise on 7B for main experiments; reserve 32B for the primary table |
| Venue expiry | Move to an alternative workshop (ICLR / ACL / NeurIPS); the protocol stays fixed |

## 8. Open items (repository scaffold)

* Pin model revisions (`python tools/pin_models.py --write`) and fill the `null` budgets and
  data lists in `configs/protocol.yaml`, then set `frozen: true`.
* Generate labels off Kaggle (`tools/label_generation`), freeze the manifest, upload `data/` as a
  Kaggle Dataset.
* Implement the `TODO` methods of each stream; until then every run is a synthetic dry run.
* Confirm the venue and replace the placeholder reference entries in `paper/references.bib`.
