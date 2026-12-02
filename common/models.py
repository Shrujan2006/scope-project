"""Model registry with pinned revisions.

``configs/models.yaml`` lists the open-weight models. Main experiments must run on a model
whose ``revision`` is an exact Hugging Face commit SHA; ``TODO_PIN_ON_DAY_1`` is refused.
Synthetic / dry runs may use an unpinned model because they never load weights.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from common.env import repo_root

TODO_PIN = "TODO_PIN_ON_DAY_1"
SYNTHETIC_REVISION = "synthetic-mock"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ROLES = ("main", "secondary", "primary_table_only")


class UnpinnedModelError(RuntimeError):
    """A main experiment tried to use a model without an exact pinned revision."""


class ModelPolicyError(RuntimeError):
    """A model was requested in a way the protocol does not allow."""


def is_pinned(revision: str | None) -> bool:
    return bool(revision) and _SHA_RE.match(revision) is not None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str
    params_b: float
    role: str
    hardware_note: str = ""

    @property
    def pinned(self) -> bool:
        return is_pinned(self.revision)

    @classmethod
    def synthetic(cls) -> ModelSpec:
        """Stand-in used by dry runs and tests; it never loads weights."""
        return cls("mock", "mock/mock", SYNTHETIC_REVISION, 0.0, "main", "dry-run only")


@dataclass
class ModelRegistry:
    default_key: str
    primary_table_key: str
    models: dict[str, ModelSpec]

    def get(self, key: str) -> ModelSpec:
        if key not in self.models:
            raise KeyError(f"unknown model {key!r}; known: {sorted(self.models)}")
        return self.models[key]


def load_registry(path: str | Path | None = None) -> ModelRegistry:
    path = Path(path) if path else repo_root() / "configs" / "models.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = {}
    for key, entry in raw["models"].items():
        if entry.get("role") not in ROLES:
            raise ValueError(f"{key}: role must be one of {ROLES}")
        models[key] = ModelSpec(
            key=key,
            hf_id=entry["hf_id"],
            revision=str(entry.get("revision", TODO_PIN)),
            params_b=float(entry.get("params_b", 0.0)),
            role=entry["role"],
            hardware_note=entry.get("hardware_note", ""),
        )
    registry = ModelRegistry(raw["default_model"], raw["primary_table_model"], models)
    registry.get(registry.default_key)
    registry.get(registry.primary_table_key)
    return registry


def resolve_model(
    key: str | None = None,
    *,
    primary_table: bool = False,
    synthetic: bool = False,
    registry: ModelRegistry | None = None,
) -> ModelSpec:
    """Return the model to use for a run, enforcing the protocol.

    * Default is the 7B variant; ``primary_table=True`` selects the 32B variant.
    * A ``primary_table_only`` model is refused unless ``primary_table=True``.
    * An unpinned revision is refused unless ``synthetic=True`` (dry run).
    """
    registry = registry or load_registry()
    if key is None:
        key = registry.primary_table_key if primary_table else registry.default_key
    spec = registry.get(key)
    if spec.role == "primary_table_only" and not primary_table:
        raise ModelPolicyError(
            f"{key} is reserved for the primary results table; "
            "main experiments use the 7B default (set primary_table=True for the primary table)"
        )
    if not synthetic and not spec.pinned:
        raise UnpinnedModelError(
            f"{key} has revision {spec.revision!r}. Pin an exact commit SHA in "
            "configs/models.yaml (python tools/pin_models.py) before running main experiments."
        )
    return spec


def local_weights_dir(spec: ModelSpec, models_dir: Path) -> Path | None:
    """Folder with pre-downloaded weights (e.g. a Kaggle dataset), if present and matching.

    The folder ``<models_dir>/<spec.key>`` may contain a text file ``REVISION`` holding the
    commit SHA the weights came from; a mismatch with the pinned revision is an error.
    """
    folder = models_dir / spec.key
    if not folder.is_dir():
        return None
    marker = folder / "REVISION"
    if marker.exists():
        found = marker.read_text(encoding="utf-8").strip()
        if spec.pinned and found != spec.revision:
            raise UnpinnedModelError(
                f"weights in {folder} are revision {found}, but {spec.key} is pinned to "
                f"{spec.revision}"
            )
    return folder
