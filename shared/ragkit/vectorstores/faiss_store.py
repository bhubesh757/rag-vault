"""FAISS store: exact inner-product index on normalised vectors (cosine), one index per namespace.

Filters are applied inside FAISS with an ``IDSelectorBatch`` (pre-filtering), so
excluded chunks never compete for top-k. Persistence: a directory with one
``.faiss`` index and one ``.json`` sidecar per namespace. Use ``index="hnsw"`` for
approximate search on large corpora.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from .._optional import require
from ..errors import StoreError
from ..models import Chunk, SearchHit
from ..textutil import slug, stable_hash
from .base import Filter, VectorStore, hit, matches_filter, validate_filter


class FaissStore(VectorStore):
    backend = "faiss"

    def __init__(self, path: str | Path | None = None, index: str = "flat", hnsw_m: int = 32) -> None:
        self.faiss = require("faiss", "faiss-cpu", "the FAISS vector store")
        self.np = require("numpy", "numpy", "the FAISS vector store")
        self.path = Path(path) if path else None
        self.index_type = index
        self.hnsw_m = hnsw_m
        self._idx: dict[str, Any] = {}
        self._chunks: dict[str, dict[int, Chunk]] = {}
        self._ids: dict[str, dict[str, int]] = {}
        self._next: dict[str, int] = {}
        if self.path and self.path.is_dir():
            self._load_dir(self.path)

    def _new_index(self, dim: int) -> Any:
        f = self.faiss
        base = f.IndexHNSWFlat(dim, self.hnsw_m, f.METRIC_INNER_PRODUCT) if self.index_type == "hnsw" \
            else f.IndexFlatIP(dim)
        return f.IndexIDMap2(base)

    def _arr(self, vectors: list[list[float]]) -> Any:
        a = self.np.asarray(vectors, dtype="float32")
        if a.ndim == 1:
            a = a.reshape(1, -1)
        self.faiss.normalize_L2(a)
        return a

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        dim = len(vectors[0])
        if namespace not in self._idx:
            self._idx[namespace] = self._new_index(dim)
            self._chunks[namespace], self._ids[namespace], self._next[namespace] = {}, {}, 0
        idx = self._idx[namespace]
        if idx.d != dim:
            raise StoreError(f"namespace '{namespace}' holds {idx.d}-d vectors; got {dim}-d")
        existing = [self._ids[namespace][c.id] for c in chunks if c.id in self._ids[namespace]]
        if existing:
            if self.index_type == "hnsw":
                raise StoreError("HNSW FAISS index does not support replacing vectors; rebuild or use index='flat'")
            idx.remove_ids(self.np.asarray(existing, dtype="int64"))
        ints = []
        for c in chunks:
            if c.id in self._ids[namespace]:
                n = self._ids[namespace][c.id]
            else:
                n = self._next[namespace]
                self._next[namespace] += 1
                self._ids[namespace][c.id] = n
            self._chunks[namespace][n] = c
            ints.append(n)
        idx.add_with_ids(self._arr(vectors), self.np.asarray(ints, dtype="int64"))
        return len(chunks)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        if namespace not in self._idx:
            return 0
        ints = [self._ids[namespace].pop(i) for i in ids if i in self._ids[namespace]]
        if not ints:
            return 0
        if self.index_type == "hnsw":
            raise StoreError("HNSW FAISS index does not support deletes; rebuild or use index='flat'")
        self._idx[namespace].remove_ids(self.np.asarray(ints, dtype="int64"))
        for n in ints:
            self._chunks[namespace].pop(n, None)
        return len(ints)

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        ids = [c.id for c in self._chunks.get(namespace, {}).values() if matches_filter(c.metadata, flt)]
        return self.delete(ids, namespace)

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        idx = self._idx.get(namespace)
        if idx is None or idx.ntotal == 0 or k <= 0:
            return []
        if len(vector) != idx.d:
            raise StoreError(f"query has {len(vector)} dims; index has {idx.d}")
        q = self._arr([vector])
        chunks = self._chunks[namespace]
        if flt:
            allowed = [n for n, c in chunks.items() if matches_filter(c.metadata, flt)]
            if not allowed:
                return []
            sel = self.faiss.IDSelectorBatch(self.np.asarray(allowed, dtype="int64"))
            params = self.faiss.SearchParametersHNSW(sel=sel) if self.index_type == "hnsw" \
                else self.faiss.SearchParameters(sel=sel)
            scores, ids = idx.search(q, min(k, len(allowed)), params=params)
        else:
            scores, ids = idx.search(q, min(k, idx.ntotal))
        out = []
        for s, n in zip(scores[0], ids[0]):
            if n < 0 or int(n) not in chunks:
                continue
            c = chunks[int(n)]
            if flt and not matches_filter(c.metadata, flt):  # defence in depth
                continue
            out.append(hit(c, float(s), len(out)))
        return out

    def count(self, namespace: str = "default") -> int:
        idx = self._idx.get(namespace)
        return int(idx.ntotal) if idx is not None else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        m = self._ids.get(namespace, {})
        return [self._chunks[namespace][m[i]] for i in ids if i in m]

    def namespaces(self) -> list[str]:
        return sorted(ns for ns, idx in self._idx.items() if idx.ntotal)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        idx = self._idx.get(namespace)
        if idx is None:
            return
        for n, c in list(self._chunks[namespace].items()):
            yield c, [float(x) for x in idx.reconstruct(int(n))]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path | None = None) -> None:
        target = Path(path or self.path or "")
        if not str(target):
            raise StoreError("no path given to save the FAISS store")
        if target.suffix == ".json":
            return super().save(target)
        target.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for ns, idx in self._idx.items():
            fname = slug(ns) + "-" + str(stable_hash(ns, 10**8))
            manifest[ns] = fname
            self.faiss.write_index(idx, str(target / f"{fname}.faiss"))
            side = {"next": self._next[ns], "index_type": self.index_type,
                    "chunks": {str(n): c.model_dump() for n, c in self._chunks[ns].items()}}
            (target / f"{fname}.json").write_text(json.dumps(side), encoding="utf-8")
        (target / "namespaces.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _load_dir(self, path: Path) -> None:
        mf = path / "namespaces.json"
        if not mf.exists():
            return
        for ns, fname in json.loads(mf.read_text(encoding="utf-8")).items():
            self._idx[ns] = self.faiss.read_index(str(path / f"{fname}.faiss"))
            side = json.loads((path / f"{fname}.json").read_text(encoding="utf-8"))
            self._chunks[ns] = {int(n): Chunk(**c) for n, c in side["chunks"].items()}
            self._ids[ns] = {c.id: n for n, c in self._chunks[ns].items()}
            self._next[ns] = int(side["next"])

    def load(self, path: str | Path) -> "FaissStore":
        p = Path(path)
        if p.is_dir():
            self._load_dir(p)
            return self
        super().load(p)
        return self
