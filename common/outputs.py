"""Writing run outputs, zipping them for download, and restoring a previous session.

Every stream writes the same three things under ``outputs/<stream>/``:
``results.json``, ``method_note.md`` and ``figures/``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Any


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars, dataclasses and NaN/inf into plain JSON (NaN becomes null)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (str, bytes)):
        try:
            return to_jsonable(obj.item())
        except (ValueError, TypeError):
            return to_jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(data), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def zip_outputs(
    out_dir: str | Path,
    zip_path: str | Path,
    exclude_dirs: tuple[str, ...] = ("checkpoints",),
) -> Path:
    """Zip a stream's output folder (results, method note, figures, predictions).

    Checkpoint folders are skipped by default: they are large and only useful for resuming.
    """
    out_dir, zip_path = Path(out_dir), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out_dir.rglob("*")):
            rel = path.relative_to(out_dir)
            if path.is_file() and not any(part in exclude_dirs for part in rel.parts):
                archive.write(path, arcname=str(Path(out_dir.name) / rel))
    return zip_path


def restore_previous_session(seed_root: str | Path, outputs_dir: Path, cache_dir: Path) -> int:
    """Copy files from an earlier session into this one, never overwriting existing files.

    On Kaggle, ``/kaggle/working`` is wiped when a session ends. Save the notebook as a
    version, add that version's output as an input of the next session, and pass
    ``/kaggle/input/<that-notebook>`` as ``seed_root``. The earlier ``outputs/`` (including
    checkpoints) and ``cache/`` (the LLM cache) are copied back so work continues, not restarts.
    Returns the number of files restored.
    """
    seed_root = Path(seed_root)
    restored = 0
    for sub, dest_root in (("outputs", outputs_dir), ("cache", cache_dir)):
        src_root = seed_root / sub
        if not src_root.is_dir():
            continue
        for src in src_root.rglob("*"):
            if not src.is_file():
                continue
            dest = dest_root / src.relative_to(src_root)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            restored += 1
    return restored
