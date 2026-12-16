"""VectorStore interface, metadata filter semantics and a generic JSON persistence format.

Filter semantics (every backend implements the same, and applies it *inside* search,
before top-k, so a filtered-out chunk can never reach the LLM):

    {"tenant": "acme"}                 metadata["tenant"] == "acme"
    {"acl": ["hr", "all"]}             metadata["acl"] is any of these
                                       (or, when metadata["acl"] is a list, intersects them)
    {"tenant": "acme", "acl": [...]}   all keys must match (AND)

A chunk that lacks a filtered key never matches.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

from ..errors import StoreError
from ..models import Chunk, SearchHit

Filter = dict[str, Any]


def _as_list(v: Any) -> list[Any]:
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def matches_filter(metadata: dict[str, Any], flt: Filter | None) -> bool:
    """True if ``metadata`` satisfies ``flt`` (see module docstring)."""
    if not flt:
        return True
    for key, want in flt.items():
        if key not in metadata or metadata[key] is None:
            return False
        have = _as_list(metadata[key])
        wanted = _as_list(want)
        if not wanted:
            return False
        if not any(h in wanted for h in have):
            return False
    return True


def validate_filter(flt: Filter | None) -> Filter:
    """Check filter shape (str keys; scalar or list of scalars values)."""
    if not flt:
        return {}
    if not isinstance(flt, dict):
        raise StoreError("filter must be a dict")
    for k, v in flt.items():
        if not isinstance(k, str) or not k:
            raise StoreError("filter keys must be non-empty strings")
        for x in _as_list(v):
            if not isinstance(x, (str, int, float, bool)):
                raise StoreError(f"filter value for '{k}' must be a scalar or list of scalars")
    return dict(flt)


class VectorStore(ABC):
    """Abstract vector store with isolated namespaces."""

    backend: str = "base"

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        """Insert or replace chunks (by id) with their vectors. Returns the number written."""

    @abstractmethod
    def delete(self, ids: list[str], namespace: str = "default") -> int:
        """Delete chunks by id. Returns the number deleted (best effort for remote stores)."""

    @abstractmethod
    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        """Delete chunks whose metadata matches ``flt``."""

    @abstractmethod
    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        """Top-k by cosine similarity among chunks matching ``filter``."""

    @abstractmethod
    def count(self, namespace: str = "default") -> int:
        """Number of chunks in ``namespace``."""

    @abstractmethod
    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        """Fetch chunks by id (missing ids are skipped)."""

    @abstractmethod
    def namespaces(self) -> list[str]:
        """Namespaces that currently hold data."""

    @abstractmethod
    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        """Iterate every (chunk, vector) in ``namespace``."""

    # ------------------------------------------------------------ helpers
    def chunks(self, namespace: str = "default", flt: Filter | None = None) -> list[Chunk]:
        """All chunks in a namespace (optionally filtered) — used to build BM25 indexes."""
        return [c for c, _ in self.export(namespace) if matches_filter(c.metadata, flt)]

    @staticmethod
    def _check(chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise StoreError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if vectors:
            d = len(vectors[0])
            if any(len(v) != d for v in vectors):
                raise StoreError("vectors have mixed dimensions")

    def save(self, path: str | Path) -> None:
        """Write every namespace to a portable JSON file (backends with native persistence may override)."""
        payload = {"version": 1, "backend": self.backend, "namespaces": {}}
        for ns in self.namespaces():
            payload["namespaces"][ns] = [{"chunk": c.model_dump(), "vector": [round(x, 7) for x in v]}
                                         for c, v in self.export(ns)]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(p)

    def load(self, path: str | Path) -> "VectorStore":
        """Load the portable JSON format written by :meth:`save` (upserts into this store)."""
        p = Path(path)
        if not p.is_file():
            raise StoreError(f"index file not found: {p}")
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise StoreError(f"{p}: corrupt index file: {exc}") from exc
        for ns, rows in payload.get("namespaces", {}).items():
            if rows:
                self.upsert([Chunk(**r["chunk"]) for r in rows], [r["vector"] for r in rows], namespace=ns)
        return self

    def close(self) -> None:
        """Release resources (no-op by default)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(backend={self.backend!r})"


def hit(chunk: Chunk, score: float, rank: int) -> SearchHit:
    return SearchHit(chunk=chunk, score=float(score), retriever="dense", rank=rank)
