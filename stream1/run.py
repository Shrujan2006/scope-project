"""Stream 1 entry point: ``python -m stream1.run --config configs/stream1.yaml --out DIR``.

Today this runs the synthetic dry-run path only: it exercises the data flow, the schema, the
metrics and the output files with the two trivial baselines.
"""

from __future__ import annotations

import numpy as np

from common.figures import reliability_diagram
from common.metrics import accuracy, brier_score, expected_calibration_error, f1_score
from common.runner import RunContext, RunResult, prepare_real_mode, run_stream
from common.schema import PredictionRecord, TestForecast, write_jsonl
from common.synthetic import make_synthetic_tasks
from stream1.graph import build_dependency_graph, provenance_counts
from stream1.methods import METHOD_STATUS, all_tests_affected, random_baseline

STREAM = "stream1"

_DEMO_FILES = {
    "pkg/a.py": "def f():\n    return g()\n\ndef g():\n    return 1\n",
    "pkg/b.py": "from pkg.a import f\n\ndef h():\n    return f()\n\ndef k(x):\n    return x.g()\n",
}


def run(ctx: RunContext) -> RunResult:
    if not ctx.synthetic:
        prepare_real_mode(ctx)
        raise NotImplementedError("TODO: stream1 real-mode pipeline (frozen data + pinned model)")

    cfg = ctx.config.get("synthetic", {})
    n_tasks = ctx.limit or int(cfg.get("n_tasks", 30))
    tasks = make_synthetic_tasks(n_tasks, int(cfg.get("n_tests", 20)), ctx.seed)
    rng = np.random.default_rng(ctx.seed)

    predictors = {
        "random": lambda t: random_baseline(t, rng),
        "all_tests_affected": all_tests_affected,
    }
    results, series, records = {}, {}, []
    for name, predict in predictors.items():
        y, p, groups = [], [], []
        for task in tasks:
            probs = predict(task)
            failing = sorted(t for t, v in probs.items() if v >= 0.5)
            records.append(
                PredictionRecord(
                    task_id=task.task_id,
                    repo=task.repo,
                    method=name,
                    model="none",
                    model_revision="n/a",
                    seed=ctx.seed,
                    changed_symbols=task.changed_symbols,
                    test_forecast=TestForecast(failing=failing, p_fail=probs),
                    split=task.split,
                )
            )
            for test in task.tests:
                y.append(int(test in task.regressions))
                p.append(probs[test])
                groups.append(task.task_id)
        y, p = np.array(y), np.array(p)
        yhat = (p >= 0.5).astype(int)
        results[name] = {
            "accuracy": ctx.ci(accuracy, y, yhat, groups=groups),
            "f1": ctx.ci(f1_score, y, yhat, groups=groups),
            "brier": ctx.ci(brier_score, y, p, groups=groups),
            "ece": ctx.ci(expected_calibration_error, y, p, groups=groups),
            "n_test_pairs": int(len(y)),
            "n_tasks": len(tasks),
        }
        series[name] = (y, p)

    reliability_diagram(
        series, ctx.figure_path("calibration.png"), "Stream 1: calibration", synthetic=True
    )
    write_jsonl(ctx.out_dir / "predictions.jsonl", records)

    graph = build_dependency_graph(_DEMO_FILES)
    note = (
        "Dry run on toy data. Unit: one (patch, test) pair; confidence intervals resample whole "
        "patches. Implemented: `random` and `all_tests_affected`. TODO: `llm_self_review`, "
        "`graph`, `llm_forecast`, `hybrid` (see stream1/README.md). The `graph_smoke` entry in "
        "results.json counts observed vs inferred edges of a two-file demo repository."
    )
    return RunResult(
        results=results,
        method_note=note,
        methods_status=dict(METHOD_STATUS),
        extra={
            "evaluation_split": "all splits pooled (dry run only)",
            "graph_smoke": {
                "nodes": graph.number_of_nodes(),
                "edges": provenance_counts(graph),
            },
        },
    )


def main(argv: list[str] | None = None) -> int:
    return run_stream(STREAM, run, argv)


if __name__ == "__main__":
    raise SystemExit(main())
