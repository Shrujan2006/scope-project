"""Episodic error memory: SQLite store + embedding search.

Each episode is one past patch with the prediction made for it, the real outcome, and an error
class. ``search`` returns the most similar past episodes, optionally restricted to a memory
mode (the baselines and ablations of the experiment):

    full            every episode (errors and successes)
    errors_only     only episodes whose prediction was wrong   (ablation)
    successes_only  only episodes whose prediction was right   (baseline)
    shuffled        every episode, with outcomes permuted      (baseline)
    none            no retrieval                               (baseline)

Embedders: ``HashingEmbedder`` (CPU, dependency-free, used by the dry run) and
``SentenceTransformerEmbedder`` (real runs; UNTESTED here). Search is exact cosine similarity
with NumPy; ``use_faiss=True`` switches to a FAISS flat inner-product index (UNTESTED here).
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass

import numpy as np

MODES = ("none", "full", "errors_only", "successes_only", "shuffled")


def classify_error(predicted_p: float, outcome: int, threshold: float = 0.5) -> str:
    """Error class of one prediction of a binary outcome (1 = the change was dangerous)."""
    predicted = predicted_p >= threshold
    if outcome == 1:
        return "true_positive" if predicted else "false_negative"
    return "false_positive" if predicted else "true_negative"


def is_error(error_class: str) -> bool:
    return error_class in ("false_negative", "false_positive")


class HashingEmbedder:
    """Signed hashed bag-of-words, L2-normalised. Deterministic and needs only NumPy."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            digest = hashlib.md5(token.encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class SentenceTransformerEmbedder:
    """sentence-transformers embedder (UNTESTED here). Pin the model revision on Day 1."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, revision=revision)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        vec = np.asarray(self.model.encode(text, normalize_embeddings=True), dtype=np.float32)
        return vec


@dataclass
class Episode:
    episode_id: int
    task_id: str
    repo: str
    patch_text: str
    predicted_p: float
    outcome: int
    error_class: str
    similarity: float = 0.0


class ErrorMemory:
    def __init__(self, path: str = ":memory:", embedder=None, use_faiss: bool = False) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.use_faiss = use_faiss
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS episodes ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, repo TEXT, patch_text TEXT, "
            "predicted_p REAL, outcome INTEGER, error_class TEXT, embedding BLOB)"
        )
        self.db.commit()

    def add(
        self, task_id: str, repo: str, patch_text: str, predicted_p: float, outcome: int
    ) -> str:
        error_class = classify_error(predicted_p, outcome)
        vec = self.embedder.embed(patch_text).astype(np.float32)
        self.db.execute(
            "INSERT INTO episodes (task_id, repo, patch_text, predicted_p, outcome, error_class, "
            "embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (task_id, repo, patch_text, predicted_p, int(outcome), error_class, vec.tobytes()),
        )
        self.db.commit()
        return error_class

    def __len__(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def _load(self, mode: str, exclude_repo: str | None) -> tuple[list[Episode], np.ndarray]:
        rows = self.db.execute(
            "SELECT id, task_id, repo, patch_text, predicted_p, outcome, error_class, embedding "
            "FROM episodes ORDER BY id"
        ).fetchall()
        episodes, vectors = [], []
        for row in rows:
            ep = Episode(*row[:7])
            if exclude_repo is not None and ep.repo == exclude_repo:
                continue
            if mode == "errors_only" and not is_error(ep.error_class):
                continue
            if mode == "successes_only" and is_error(ep.error_class):
                continue
            episodes.append(ep)
            vectors.append(np.frombuffer(row[7], dtype=np.float32))
        matrix = np.vstack(vectors) if vectors else np.zeros((0, self.embedder.dim), np.float32)
        return episodes, matrix

    def search(
        self,
        query_text: str,
        k: int = 5,
        mode: str = "full",
        exclude_repo: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[Episode]:
        """Return up to ``k`` most similar episodes under ``mode`` (``none`` returns nothing)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "none":
            return []
        episodes, matrix = self._load(mode, exclude_repo)
        if not episodes:
            return []
        if mode == "shuffled":
            rng = rng or np.random.default_rng(0)
            outcomes = rng.permutation([e.outcome for e in episodes])
            for ep, outcome in zip(episodes, outcomes, strict=False):
                ep.outcome = int(outcome)
        query = self.embedder.embed(query_text).astype(np.float32)
        top = self._top_k(matrix, query, k)
        results = []
        for idx, score in top:
            ep = episodes[idx]
            ep.similarity = float(score)
            results.append(ep)
        return results

    def _top_k(self, matrix: np.ndarray, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, len(matrix))
        if self.use_faiss:
            import faiss

            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            scores, ids = index.search(query[None, :], k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=False) if i >= 0]
        scores = matrix @ query
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]  # ties: older episode first
        return [(int(i), float(scores[i])) for i in order]


def corrected_probability(base_p: float, neighbours: list[Episode], alpha: float = 0.5) -> float:
    """Toy retrieval-augmented predictor used by the dry run.

    Shifts the base probability by the mean residual (outcome - earlier prediction) of the
    retrieved episodes. The real predictor (TODO) puts the retrieved episodes in the LLM prompt.
    """
    if not neighbours:
        return base_p
    residual = float(np.mean([e.outcome - e.predicted_p for e in neighbours]))
    return float(np.clip(base_p + alpha * residual, 0.0, 1.0))
