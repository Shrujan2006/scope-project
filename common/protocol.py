"""Loader for the frozen shared protocol (configs/protocol.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from common.env import repo_root


@dataclass
class Protocol:
    protocol_version: str = "unset"
    frozen: bool = False
    seeds: list[int] = field(default_factory=lambda: [0])
    splits: list[str] = field(default_factory=lambda: ["train", "val", "heldout"])
    metrics: list[str] = field(default_factory=list)
    ece_bins: int = 10
    bootstrap_n: int = 1000
    bootstrap_alpha: float = 0.05
    bootstrap_seed: int = 12345
    k_values: list[int] = field(default_factory=lambda: [1, 5, 10, 20])
    budgets: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def default_seed(self) -> int:
        return int(self.seeds[0])


def load_protocol(path: str | Path | None = None) -> Protocol:
    path = Path(path) if path else repo_root() / "configs" / "protocol.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    boot = raw.get("bootstrap", {})
    return Protocol(
        protocol_version=str(raw.get("protocol_version", "unset")),
        frozen=bool(raw.get("frozen", False)),
        seeds=[int(s) for s in raw.get("seeds", [0])],
        splits=list(raw.get("splits", ["train", "val", "heldout"])),
        metrics=list(raw.get("metrics", [])),
        ece_bins=int(raw.get("ece_bins", 10)),
        bootstrap_n=int(boot.get("n_resamples", 1000)),
        bootstrap_alpha=float(boot.get("alpha", 0.05)),
        bootstrap_seed=int(boot.get("seed", 12345)),
        k_values=[int(k) for k in raw.get("stream3_k_values", [1, 5, 10, 20])],
        budgets=dict(raw.get("budgets", {})),
        data=dict(raw.get("data", {})),
    )
