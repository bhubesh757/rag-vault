"""In-memory vector store: exact cosine search (numpy when installed), fully isolated namespaces,
JSON persistence. Good up to ~100k chunks; use FAISS/Qdrant beyond that."""
from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Any, Iterator

from ..errors import StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, matches_filter, validate_filter

try:  # optional acceleration
    import numpy as _np  # noqa: F401
    _HAS_NP = True
except ImportError:  # pragma: no cover - exercised when numpy is absent
    _HAS_NP = False


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


class _NS:
    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.vecs: dict[str, list[float]] = {}
        self.dim: int | None = None
        self._matrix: Any = None
        self._order: list[str] = []

    def invalidate(self) -> None:
        self._matrix = None

    def matrix(self) -> tuple[Any, list[str]]:
        if self._matrix is None:
            import numpy as np
            self._order = list(self.vecs)
            self._matrix = np.asarray([self.vecs[i] for i in self._order], dtype="float32") if self._order \
                else np.zeros((0, self.dim or 1), dtype="float32")
        return self._matrix, self._order


class InMemoryStore(VectorStore):
    """Exact search store. ``path`` (optional) is loaded on open and written by :meth:`save`."""

    backend = "memory"

    def __init__(self, path: str | Path | None = None, use_numpy: bool | None = None) -> None:
        self._ns: dict[str, _NS] = {}
        self.path = Path(path) if path else None
        self.use_numpy = _HAS_NP if use_numpy is None else (use_numpy and _HAS_NP)
        if self.path and self.path.exists():
            self.load(self.path)

    def _get(self, namespace: str, create: bool = False) -> _NS | None:
        if namespace not in self._ns and create:
            self._ns[namespace] = _NS()
        return self._ns.get(namespace)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        ns = self._get(namespace, create=True)
        assert ns is not None
        dim = len(vectors[0])
        if ns.dim is not None and ns.dim != dim:
            raise StoreError(f"namespace '{namespace}' holds {ns.dim}-d vectors; got {dim}-d (rebuild the index)")
        ns.dim = dim
        for c, v in zip(chunks, vectors):
            ns.chunks[c.id] = c
            ns.vecs[c.id] = _norm(list(map(float, v)))
        ns.invalidate()
        return len(chunks)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        ns = self._get(namespace)
        if ns is None:
            return 0
        n = 0
        for i in ids:
            if ns.chunks.pop(i, None) is not None:
                ns.vecs.pop(i, None)
                n += 1
        ns.invalidate()
        return n

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        ns = self._get(namespace)
        if ns is None:
            return 0
        return self.delete([i for i, c in ns.chunks.items() if matches_filter(c.metadata, flt)], namespace)

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        ns = self._get(namespace)
        if ns is None or not ns.chunks or k <= 0:
            return []
        if ns.dim is not None and len(vector) != ns.dim:
            raise StoreError(f"query has {len(vector)} dims; namespace '{namespace}' holds {ns.dim}-d vectors")
        q = _norm(list(map(float, vector)))
        if self.use_numpy:
            import numpy as np
            mat, order = ns.matrix()
            scores = mat @ np.asarray(q, dtype="float32")
            if flt:
                allowed = np.fromiter((matches_filter(ns.chunks[i].metadata, flt) for i in order), dtype=bool,
                                      count=len(order))
                scores = np.where(allowed, scores, -np.inf)
            kk = min(k, len(order))
            idx = np.argpartition(-scores, kk - 1)[:kk]
            idx = idx[np.argsort(-scores[idx])]
            res = [(float(scores[i]), order[i]) for i in idx if np.isfinite(scores[i])]
        else:
            cand = ((sum(a * b for a, b in zip(q, v)), cid) for cid, v in ns.vecs.items()
                    if not flt or matches_filter(ns.chunks[cid].metadata, flt))
            res = heapq.nlargest(k, cand)
        return [hit(ns.chunks[cid], s, r) for r, (s, cid) in enumerate(res)]

    def count(self, namespace: str = "default") -> int:
        ns = self._get(namespace)
        return len(ns.chunks) if ns else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        ns = self._get(namespace)
        return [ns.chunks[i] for i in ids if ns and i in ns.chunks]

    def namespaces(self) -> list[str]:
        return sorted(n for n, ns in self._ns.items() if ns.chunks)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        ns = self._get(namespace)
        if ns is None:
            return
        for cid, c in list(ns.chunks.items()):
            yield c, ns.vecs[cid]

    def save(self, path: str | Path | None = None) -> None:
        target = path or self.path
        if target is None:
            raise StoreError("no path given to save the in-memory store")
        super().save(target)
