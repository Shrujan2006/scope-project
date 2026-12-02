"""Command-line scaffolding shared by the four ``stream*/run.py`` entry points.

Each stream defines ``run(ctx) -> RunResult`` and calls ``run_stream``. The runner parses
``--config/--out/--seed/--limit``, builds the context, and writes the three required outputs:

    <out>/results.json    metrics (with 95% CIs), method status, metadata
    <out>/method_note.md  short description of what was run
    <out>/figures/        generated figures

Only the dry-run (``mode: synthetic``) path exists today. ``mode: real`` checks that the frozen
data and a pinned model are available and then stops with a TODO message.
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from common import env
from common.cache import Checkpoint
from common.data import FrozenData, FrozenDataError, load_frozen_data
from common.metrics import bootstrap_ci
from common.models import ModelPolicyError, ModelSpec, UnpinnedModelError, resolve_model
from common.outputs import write_json, write_text
from common.protocol import Protocol, load_protocol
from common.schema import SCHEMA_VERSION

SYNTHETIC_WARNING = (
    "SYNTHETIC DRY RUN: data come from a toy random generator that only exercises the "
    "pipeline. These numbers are not research results and must not be reported as such."
)


@dataclass
class RunContext:
    stream: str
    config: dict[str, Any]
    out_dir: Path
    seed: int
    limit: int | None
    mode: str
    paths: env.Paths
    protocol: Protocol

    @property
    def synthetic(self) -> bool:
        return self.mode == "synthetic"

    @property
    def n_boot(self) -> int:
        """Resamples for the CIs. A config override is honoured only in dry runs, so a real run
        always uses the frozen protocol value."""
        if self.synthetic:
            return int(self.config.get("bootstrap_n", self.protocol.bootstrap_n))
        return self.protocol.bootstrap_n

    def figure_path(self, name: str) -> Path:
        return self.out_dir / "figures" / name

    def checkpoint(self, name: str) -> Checkpoint:
        return Checkpoint(self.out_dir / "checkpoints" / f"{name}.jsonl")

    def ci(self, metric_fn: Callable[..., float], *arrays: Any, groups: Any = None) -> dict:
        """95% bootstrap CI using the protocol's seed and alpha."""
        result = bootstrap_ci(
            metric_fn,
            *arrays,
            groups=groups,
            n_boot=self.n_boot,
            alpha=self.protocol.bootstrap_alpha,
            seed=self.protocol.bootstrap_seed,
        )
        return result.as_dict()


@dataclass
class RunResult:
    results: dict[str, Any]
    method_note: str
    methods_status: dict[str, str]  # method -> "implemented" | "todo"
    extra: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path | None, root: Path | None = None) -> dict[str, Any]:
    if path is None:
        return {}
    candidate = Path(path)
    if not candidate.exists() and root is not None:
        candidate = root / path
    if not candidate.exists():
        raise FileNotFoundError(f"config not found: {path}")
    return yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}


def build_parser(stream: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m {stream}.run", description=f"{stream} runner")
    parser.add_argument("--config", default=f"configs/{stream}.yaml", help="YAML config file")
    parser.add_argument("--out", default=None, help="output folder (default: <outputs>/<stream>)")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: protocol)")
    parser.add_argument("--limit", type=int, default=None, help="use at most this many tasks")
    parser.add_argument("--mode", choices=["synthetic", "real"], default=None)
    return parser


def prepare_real_mode(
    ctx: RunContext, needs_model: bool = True
) -> tuple[FrozenData, ModelSpec | None]:
    """Gate for ``mode: real``: frozen data must verify and the model must be pinned."""
    data = load_frozen_data(ctx.paths.data_dir)
    spec = None
    if needs_model:
        spec = resolve_model(
            ctx.config.get("model"), primary_table=bool(ctx.config.get("primary_table", False))
        )
    return data, spec


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def run_stream(
    stream: str,
    run_fn: Callable[[RunContext], RunResult],
    argv: Sequence[str] | None = None,
) -> int:
    args = build_parser(stream).parse_args(argv)
    paths = env.get_paths()
    protocol = load_protocol()
    config = load_config(args.config, paths.repo_root)
    mode = args.mode or config.get("mode", "synthetic")
    seed = args.seed if args.seed is not None else protocol.default_seed
    out_dir = Path(args.out) if args.out else paths.stream_output_dir(stream)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    env.set_seeds(seed)

    ctx = RunContext(stream, config, out_dir, seed, args.limit, mode, paths, protocol)
    started = _now()
    try:
        result = run_fn(ctx)
    except (NotImplementedError, FrozenDataError, UnpinnedModelError, ModelPolicyError) as exc:
        print(f"error: {exc}")
        return 2

    if ctx.synthetic:
        model = ModelSpec.synthetic()
    else:
        model = resolve_model(
            config.get("model"), primary_table=bool(config.get("primary_table", False))
        )
    document: dict[str, Any] = {
        "stream": stream,
        "schema_version": SCHEMA_VERSION,
        "synthetic": ctx.synthetic,
        "methods_status": result.methods_status,
        "results": result.results,
        "meta": {
            "seed": seed,
            "limit": args.limit,
            "mode": mode,
            "config": config,
            "model": {"key": model.key, "revision": model.revision},
            "protocol_version": protocol.protocol_version,
            "protocol_frozen": protocol.frozen,
            "started_utc": started,
            "finished_utc": _now(),
            "on_kaggle": paths.on_kaggle,
            "git_commit": env.git_commit(paths.repo_root),
        },
        **result.extra,
    }
    note = f"# {stream}: method note\n\n"
    if ctx.synthetic:
        document["warning"] = SYNTHETIC_WARNING
        note += f"> **{SYNTHETIC_WARNING}**\n\n"
    note += result.method_note.rstrip() + "\n"
    write_json(out_dir / "results.json", document)
    write_text(out_dir / "method_note.md", note)
    print(f"{stream}: wrote results.json, method_note.md and figures/ to {out_dir}")
    return 0
