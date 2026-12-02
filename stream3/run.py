"""Stream 3 entry point: ``python -m stream3.run --config configs/stream3.yaml --out DIR``.

Synthetic dry-run only: evaluates the four implemented baseline rankers on toy patches.
Detection rate at k = share of failing patches for which at least one truly failing test is
among the first k executed tests.
"""

from __future__ import annotations

import numpy as np

from common.figures import line_plot
from common.metrics import detected_at_k
from common.runner import RunContext, RunResult, prepare_real_mode, run_stream
from common.synthetic import make_synthetic_tasks
from stream3.rankers import (
    METHOD_STATUS,
    coverage_k,
    full_suite,
    random_k,
    recent_failed_k,
)

STREAM = "stream3"


def _nanmean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def run(ctx: RunContext) -> RunResult:
    if not ctx.synthetic:
        prepare_real_mode(ctx, needs_model=False)
        raise NotImplementedError("TODO: stream3 real-mode pipeline (frozen labels, test budget)")

    cfg = ctx.config.get("synthetic", {})
    n_tasks = ctx.limit or int(cfg.get("n_tasks", 60))
    tasks = make_synthetic_tasks(n_tasks, int(cfg.get("n_tests", 20)), ctx.seed)
    ks = [int(k) for k in ctx.config.get("k_values", ctx.protocol.k_values)]

    results, curves = {}, {}
    rankers = {
        "random_k": lambda t, i: random_k(t, np.random.default_rng([ctx.seed, i])),
        "coverage_k": lambda t, i: coverage_k(t),
        "recent_failed_k": lambda t, i: recent_failed_k(t),
    }
    for name, rank in rankers.items():
        results[name] = {}
        for k in ks:
            flags = np.array(
                [detected_at_k(t.regressions, rank(t, i), k) for i, t in enumerate(tasks)]
            )
            detection = ctx.ci(_nanmean, flags)
            results[name][f"k={k}"] = {
                "detection_rate": detection,
                "detections_per_test_run": detection["value"] / k,
                "n_failing_patches": int(np.isfinite(flags).sum()),
            }
        curves[name] = (ks, [results[name][f"k={k}"]["detection_rate"]["value"] for k in ks])

    flags = np.array([detected_at_k(t.regressions, full_suite(t), len(t.tests)) for t in tasks])
    n_tests = len(tasks[0].tests)
    results["full_suite"] = {
        f"k={n_tests} (all tests)": {
            "detection_rate": ctx.ci(_nanmean, flags),
            "detections_per_test_run": _nanmean(flags) / n_tests,
            "n_failing_patches": int(np.isfinite(flags).sum()),
        }
    }

    line_plot(
        curves,
        ctx.figure_path("detection_vs_k.png"),
        "Stream 3: failure detection rate vs tests run",
        "k (tests executed)",
        "detection rate",
        synthetic=True,
    )
    note = (
        "Dry run on toy data. Detection rate at k is computed over patches that have at least "
        "one failing test; confidence intervals resample patches. Implemented: `full_suite`, "
        "`random_k`, `coverage_k`, `recent_failed_k`. TODO: `info_gain_k` (see "
        "stream3/README.md)."
    )
    return RunResult(
        results=results,
        method_note=note,
        methods_status=dict(METHOD_STATUS),
        extra={"k_values": ks, "evaluation_split": "all splits pooled (dry run only)"},
    )


def main(argv: list[str] | None = None) -> int:
    return run_stream(STREAM, run, argv)


if __name__ == "__main__":
    raise SystemExit(main())
