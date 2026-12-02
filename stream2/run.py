"""Stream 2 entry point: ``python -m stream2.run --config configs/stream2.yaml --out DIR``.

Synthetic dry-run only: replays toy agent decisions and sweeps the deferral threshold for the
token-likelihood baseline and the self-confidence signal.
"""

from __future__ import annotations

import numpy as np

from common.figures import line_plot
from common.metrics import deferral_curve, expected_calibration_error
from common.runner import RunContext, RunResult, prepare_real_mode, run_stream
from common.synthetic import make_synthetic_tasks
from stream2.methods import (
    METHOD_STATUS,
    curve_area,
    self_confidence_risk,
    token_likelihood_risk,
)

STREAM = "stream2"


def run(ctx: RunContext) -> RunResult:
    if not ctx.synthetic:
        prepare_real_mode(ctx)
        raise NotImplementedError("TODO: stream2 real-mode pipeline (replay agent decisions)")

    cfg = ctx.config.get("synthetic", {})
    n_tasks = ctx.limit or int(cfg.get("n_tasks", 60))
    tasks = make_synthetic_tasks(n_tasks, int(cfg.get("n_tests", 20)), ctx.seed)
    dangerous = np.array([int(t.dangerous) for t in tasks])

    signals = {"token_likelihood": token_likelihood_risk, "self_confidence": self_confidence_risk}
    results, curves = {}, {}
    for name, fn in signals.items():
        risk = np.array([fn(t) for t in tasks])
        curve = deferral_curve(dangerous, risk)
        curves[name] = (curve["false_deferral_rate"], curve["dangerous_change_recall"])
        results[name] = {
            "curve": curve,
            "curve_area": ctx.ci(curve_area, dangerous, risk),
            "ece": ctx.ci(expected_calibration_error, dangerous, risk),  # risk used as P(dangerous)
            "n_tasks": len(tasks),
            "n_dangerous": int(dangerous.sum()),
        }

    line_plot(
        curves,
        ctx.figure_path("deferral_curve.png"),
        "Stream 2: dangerous-change recall vs false-deferral rate",
        "false-deferral rate",
        "dangerous-change recall",
        synthetic=True,
    )
    note = (
        "Dry run on toy data. Each signal is a risk score; the agent defers when risk >= "
        "threshold. Implemented: `token_likelihood` (baseline) and `self_confidence`. TODO: "
        "`ensemble_disagreement`, `graph_risk`, `composite_risk` (see stream2/README.md). ECE "
        "treats the risk score as the probability that the change is dangerous."
    )
    return RunResult(
        results=results,
        method_note=note,
        methods_status=dict(METHOD_STATUS),
        extra={"evaluation_split": "all splits pooled (dry run only)"},
    )


def main(argv: list[str] | None = None) -> int:
    return run_stream(STREAM, run, argv)


if __name__ == "__main__":
    raise SystemExit(main())
