"""Read-only access to the frozen data (task lists, labels, splits).

Streams only READ these files. They are produced off Kaggle by ``tools/label_generation``
(which needs Docker) and then distributed as a Kaggle Dataset or committed to ``data/``.

Expected layout (see data/README.md):

    manifest.json        {"project": "scope", "files": {"<relative path>": "<sha256>", ...}, ...}
    tasks.jsonl          one frozen task per line: task_id, repo, base_commit, split, ...
    splits.json          {"train": [repos], "val": [repos], "heldout": [repos]}
    labels/*.jsonl       one LabelRecord per line
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.env import MANIFEST_NAME
from common.schema import LabelRecord, SchemaError, read_jsonl, read_label_records


class FrozenDataError(RuntimeError):
    """Frozen data is missing, incomplete or does not match its manifest."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: str | Path) -> list[str]:
    """Return a list of problems (empty list means every listed file matches its hash)."""
    root = Path(root)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        return [f"missing {MANIFEST_NAME} in {root}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for rel, expected in manifest.get("files", {}).items():
        target = root / rel
        if not target.exists():
            problems.append(f"missing file: {rel}")
        elif file_sha256(target) != expected:
            problems.append(f"hash mismatch: {rel}")
    return problems


@dataclass
class FrozenData:
    root: Path
    manifest: dict[str, Any]
    tasks: list[dict[str, Any]] = field(default_factory=list)
    splits: dict[str, list[str]] = field(default_factory=dict)
    labels: list[LabelRecord] = field(default_factory=list)

    def labels_for(self, split: str) -> list[LabelRecord]:
        return [r for r in self.labels if r.split == split]


def load_frozen_data(root: str | Path, verify: bool = True) -> FrozenData:
    """Load tasks, splits and labels. Raises ``FrozenDataError`` with a fix hint if absent."""
    root = Path(root)
    if not (root / MANIFEST_NAME).exists():
        raise FrozenDataError(
            f"No frozen data at {root}. Generate labels off Kaggle (tools/label_generation), "
            "upload data/ as a Kaggle Dataset (docs/kaggle_dataset_upload.md) and attach it to "
            "the notebook, or set SCOPE_DATA_DIR."
        )
    if verify:
        problems = verify_manifest(root)
        if problems:
            raise FrozenDataError("frozen data failed verification: " + "; ".join(problems))
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    splits_path = root / "splits.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8")) if splits_path.exists() else {}
    labels: list[LabelRecord] = []
    for path in sorted((root / "labels").glob("*.jsonl")):
        try:
            labels.extend(read_label_records(path))
        except SchemaError as exc:
            raise FrozenDataError(f"{path}: {exc}") from exc
    return FrozenData(
        root=root,
        manifest=manifest,
        tasks=list(read_jsonl(root / "tasks.jsonl")),
        splits=splits,
        labels=labels,
    )
