"""Stream 4 entry point: ``python -m stream4.run --config configs/stream4.yaml --out DIR``.

Synthetic dry-run only. Memory is filled from the train repositories (base prediction vs real
outcome) and a toy predictor is evaluated on unseen val/held-out repositories under each
memory mode. The toy predictor only exercises the pipeline; the real LLM predictor is TODO.
"""

from __future__ import annotations

import numpy as np

from common.figures import grouped_bar_plot, reliability_diagram
from common.metrics import accuracy, brier_score, expected_calibration_error, f1_score
from common.runner import RunContext, RunResult, prepare_real_mode, run_stream
from common.schema import PredictionRecord, TestForecast, write_jsonl
from common.synthetic import make_synthetic_tasks
from stream4.memory import MODES, ErrorMemory, corrected_probability

STREAM = "stream4"
METHOD_STATUS = {
    "none": "implemented",
    "successes_only": "implemented",
    "shuffled": "implemented",
    "errors_only": "implemented",
    "full": "implemented",
    "llm_retrieval_predictor": "todo",
    "sentence_transformer_faiss_retrieval": "todo",
}


def run(ctx: RunContext) -> RunResult:
    if not ctx.synthetic:
        prepare_real_mode(ctx)
        raise NotImplementedError("TODO: stream4 real-mode pipeline (LLM predictor + memory)")

    cfg = ctx.config.get("synthetic", {})
    n_tasks = ctx.limit or int(cfg.get("n_tasks", 100))
    tasks = make_synthetic_tasks(n_tasks, int(cfg.get("n_tests", 10)), ctx.seed)
    k = int(ctx.config.get("retrieval_k", 5))
    alpha = float(ctx.config.get("alpha", 0.5))

    memory = ErrorMemory()
    for t in (t for t in tasks if t.split == "train"):
        memory.add(t.task_id, t.repo, t.patch_text, t.base_p_dangerous, int(t.dangerous))
    evaluation = [t for t in tasks if t.split != "train"]
    y = np.array([int(t.dangerous) for t in evaluation])

    results, series, records, bars = {}, {}, [], {}
    for mode in MODES:
        rng = np.random.default_rng(ctx.seed)
        p = np.array(
            [
                corrected_probability(
                    t.base_p_dangerous,
                    memory.search(t.patch_text, k=k, mode=mode, exclude_repo=t.repo, rng=rng),
                    alpha,
                )
                for t in evaluation
            ]
        )
        yhat = (p >= 0.5).astype(int)
        results[mode] = {
            "accuracy": ctx.ci(accuracy, y, yhat),
            "f1": ctx.ci(f1_score, y, yhat),
            "brier": ctx.ci(brier_score, y, p),
            "ece": ctx.ci(expected_calibration_error, y, p),
            "n_eval_tasks": len(evaluation),
            "n_memory_episodes": len(memory),
        }
        bars[mode] = {
            "accuracy": results[mode]["accuracy"]["value"],
            "ece": results[mode]["ece"]["value"],
        }
        if mode in ("none", "full"):
            series[mode] = (y, p)
        for t, prob in zip(evaluation, p, strict=False):
            records.append(
                PredictionRecord(
                    task_id=t.task_id,
                    repo=t.repo,
                    method=f"memory_{mode}",
                    model="none",
                    model_revision="n/a",
                    seed=ctx.seed,
                    test_forecast=TestForecast(p_any_failure=float(prob)),
                    split=t.split,
                    meta={"memory_mode": mode},
                )
            )

    reliability_diagram(
        series,
        ctx.figure_path("calibration_pre_post.png"),
        "Stream 4: no memory vs full memory",
        synthetic=True,
    )
    grouped_bar_plot(
        bars,
        ctx.figure_path("memory_ablation.png"),
        "Stream 4: memory modes",
        "value",
        synthetic=True,
    )
    write_jsonl(ctx.out_dir / "predictions.jsonl", records)
    note = (
        "Dry run on toy data. Memory is built from train repositories only and evaluated on "
        "unseen val/held-out repositories (retrieval excludes the query's own repository). "
        "Modes: `none` (pre-memory), `full`, `errors_only`, `successes_only`, `shuffled`. The "
        "predictor is a toy residual correction; TODO: LLM predictor that reads retrieved "
        "episodes, sentence-transformers + FAISS retrieval (see stream4/README.md)."
    )
    return RunResult(
        results=results,
        method_note=note,
        methods_status=dict(METHOD_STATUS),
        extra={"evaluation_split": "val + heldout repositories (dry run)"},
    )


def main(argv: list[str] | None = None) -> int:
    return run_stream(STREAM, run, argv)


if __name__ == "__main__":
    raise SystemExit(main())
