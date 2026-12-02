"""Disk cache for LLM calls and resumable loop checkpoints.

Kaggle sessions reset and GPU quota is weekly, so nothing expensive may be recomputed:

* ``LLMCache`` stores one JSON line per call, keyed by
  ``sha256(model, pinned revision, sha256(prompt), params)``.
* ``Checkpoint`` stores one JSON line per finished loop item; a restarted loop skips what
  is already on disk and continues.

Both are append-only JSONL files that are flushed and fsynced after every write. A line left
half-written by a killed session is skipped on load and the file is repaired before the next
append.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from common.schema import read_jsonl


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def cache_key(model: str, revision: str, prompt: str, params: dict[str, Any] | None = None) -> str:
    """Key for one LLM call. Changing any of model, revision, prompt or params changes it."""
    payload = {
        "model": model,
        "revision": revision,
        "prompt_sha256": sha256_text(prompt),
        "params": params or {},
    }
    return sha256_text(canonical_json(payload))


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


class JsonlStore:
    """Append-only JSONL file indexed by one key field."""

    def __init__(self, path: str | Path, key_field: str) -> None:
        self.path = Path(path)
        self.key_field = key_field
        self._lock = threading.Lock()
        self._rows: dict[str, dict[str, Any]] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for row in read_jsonl(self.path, skip_corrupt=True):
            if self.key_field in row:
                self._rows[str(row[self.key_field])] = row
        self._repair_tail()

    def _repair_tail(self) -> None:
        """Make sure the file ends with a newline so the next append starts on a fresh line."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            last = handle.read(1)
        if last != b"\n":
            with self.path.open("ab") as handle:
                handle.write(b"\n")

    def __contains__(self, key: str) -> bool:
        return str(key) in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._rows.get(str(key))

    def rows(self) -> list[dict[str, Any]]:
        return list(self._rows.values())

    def add(self, row: dict[str, Any]) -> bool:
        """Append ``row`` unless its key is already stored. Returns True if written."""
        key = str(row[self.key_field])
        with self._lock:
            if key in self._rows:
                return False
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._rows[key] = row
            return True


class LLMCache:
    """Cache of LLM responses for one (model, revision) pair."""

    def __init__(self, directory: str | Path, model: str, revision: str) -> None:
        self.model = model
        self.revision = revision
        filename = f"{_safe(model)}__{_safe(revision)[:16]}.jsonl"
        self.store = JsonlStore(Path(directory) / "llm" / filename, key_field="key")
        self.hits = 0
        self.misses = 0

    def key(self, prompt: str, params: dict[str, Any] | None = None) -> str:
        return cache_key(self.model, self.revision, prompt, params)

    def get(self, prompt: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        row = self.store.get(self.key(prompt, params))
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return row["response"]

    def put(self, prompt: str, params: dict[str, Any] | None, response: dict[str, Any]) -> None:
        self.store.add(
            {
                "key": self.key(prompt, params),
                "model": self.model,
                "revision": self.revision,
                "prompt_sha256": sha256_text(prompt),
                "params": params or {},
                "response": response,
            }
        )

    def __len__(self) -> int:
        return len(self.store)


class Checkpoint:
    """Resumable loop progress: one JSON line per finished item, keyed by ``id``."""

    def __init__(self, path: str | Path, id_field: str = "id") -> None:
        self.id_field = id_field
        self.store = JsonlStore(path, key_field=id_field)

    def done(self, item_id: str) -> bool:
        return item_id in self.store

    def pending(self, ids: Iterable[str]) -> list[str]:
        return [i for i in ids if not self.done(i)]

    def record(self, item_id: str, payload: dict[str, Any]) -> None:
        self.store.add({self.id_field: item_id, **payload})

    def process(
        self,
        items: Iterable[Any],
        fn: Callable[[Any], dict[str, Any]],
        id_fn: Callable[[Any], str],
    ) -> list[dict[str, Any]]:
        """Run ``fn`` on items not yet recorded; return all rows in item order."""
        rows = []
        for item in items:
            item_id = id_fn(item)
            if not self.done(item_id):
                self.record(item_id, fn(item))
            rows.append(self.store.get(item_id))
        return rows

    def __len__(self) -> int:
        return len(self.store)
