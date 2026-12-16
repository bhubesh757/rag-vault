"""Pinecone store (``pinecone`` package v5+). Namespaces map to Pinecone namespaces.

Metadata: Pinecone accepts strings, numbers, booleans and lists of strings; anything
else is stored as a JSON string under ``<key>__json``. Chunk text lives in
``_text`` (Pinecone caps metadata at 40 KB per vector). Filters compile to
``{"key": {"$in": [...]}}``, which Pinecone applies during the ANN search.
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterator

from .._optional import require
from ..errors import ConfigError, StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, matches_filter, validate_filter

_RESERVED = ("_text", "_doc_id", "_index", "_start", "_end", "_parent_id")


def _clean_meta(md: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in md.items():
        if v is None:
            continue
        if isinstance(v, (str, bool, int, float)):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
            out[k] = list(v)
        else:
            out[f"{k}__json"] = json.dumps(v, default=str)
    return out


class PineconeStore(VectorStore):
    backend = "pinecone"

    def __init__(self, index: str = "ragkit", api_key: str | None = None, dim: int | None = None,
                 cloud: str = "aws", region: str = "us-east-1", client: Any = None, **_: Any) -> None:
        self.pc_mod = require("pinecone", "pinecone", "the Pinecone vector store")
        key = api_key or os.environ.get("PINECONE_API_KEY")
        if client is None and not key:
            raise ConfigError("PINECONE_API_KEY is not set")
        self.pc = client or self.pc_mod.Pinecone(api_key=key)
        self.index_name = index
        self.cloud, self.region = cloud, region
        self.dim = dim
        self._index: Any = None

    def _idx(self, dim: int | None = None) -> Any:
        if self._index is not None:
            return self._index
        names = self.pc.list_indexes().names()
        if self.index_name not in names:
            if dim is None:
                raise StoreError(f"Pinecone index '{self.index_name}' does not exist")
            self.pc.create_index(name=self.index_name, dimension=dim, metric="cosine",
                                 spec=self.pc_mod.ServerlessSpec(cloud=self.cloud, region=self.region))
        self._index = self.pc.Index(self.index_name)
        return self._index

    @staticmethod
    def _filter(flt: Filter) -> dict[str, Any] | None:
        if not flt:
            return None
        return {k: {"$in": list(v) if isinstance(v, (list, tuple, set)) else [v]} for k, v in flt.items()}

    @staticmethod
    def _chunk(cid: str, md: dict[str, Any]) -> Chunk:
        meta = {k: v for k, v in md.items() if k not in _RESERVED and not k.endswith("__json")}
        for k, v in md.items():
            if k.endswith("__json"):
                meta[k[:-6]] = json.loads(v)
        def field(name: str, default: Any) -> Any:
            # ragkit writes "_text" etc.; indexes filled by other tools often use plain "text"
            return md.get(f"_{name}", md.get(name, default))

        for plain in ("text", "index", "start", "end", "parent_id"):
            if f"_{plain}" not in md:
                meta.pop(plain, None)
        return Chunk(id=cid, doc_id=str(field("doc_id", cid.split("#")[0])), text=str(field("text", "")),
                     index=int(field("index", 0)), start=int(field("start", 0)), end=int(field("end", 0)),
                     parent_id=field("parent_id", None) or None, metadata=meta)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        idx = self._idx(len(vectors[0]))
        rows = []
        for c, v in zip(chunks, vectors):
            md = _clean_meta(c.metadata)
            md.update({"_text": c.text, "_doc_id": c.doc_id, "_index": c.index, "_start": c.start, "_end": c.end,
                       "_parent_id": c.parent_id or ""})
            rows.append({"id": c.id, "values": list(map(float, v)), "metadata": md})
        for i in range(0, len(rows), 100):
            idx.upsert(vectors=rows[i:i + 100], namespace=namespace)
        return len(rows)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        if not ids:
            return 0
        self._idx().delete(ids=list(ids), namespace=namespace)
        return len(ids)

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        idx = self._idx()
        if set(flt) == {"doc_id"}:  # serverless indexes cannot delete by filter; chunk ids are prefixed by doc id
            ids: list[str] = []
            for d in (flt["doc_id"] if isinstance(flt["doc_id"], list) else [flt["doc_id"]]):
                for page in idx.list(prefix=f"{d}#", namespace=namespace):
                    ids.extend(page)
            return self.delete(ids, namespace)
        try:
            idx.delete(filter=self._filter(flt), namespace=namespace)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Pinecone delete by metadata failed (serverless indexes only support delete by id "
                             f"or doc_id prefix): {exc}") from exc
        return -1

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        if k <= 0:
            return []
        res = self._idx().query(vector=list(map(float, vector)), top_k=k, filter=self._filter(flt),
                                namespace=namespace, include_metadata=True)
        out = []
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", None) or []
        for m in matches:
            get = m.get if isinstance(m, dict) else (lambda key, d=None, _m=m: getattr(_m, key, d))
            c = self._chunk(str(get("id")), dict(get("metadata") or {}))
            if flt and not matches_filter(c.metadata, flt):
                continue
            out.append(hit(c, float(get("score", 0.0) or 0.0), len(out)))
        return out

    def count(self, namespace: str = "default") -> int:
        try:
            stats = self._idx().describe_index_stats()
        except StoreError:
            return 0
        ns = (stats.namespaces or {}).get(namespace)
        return int(ns.vector_count) if ns else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        if not ids:
            return []
        res = self._idx().fetch(ids=list(ids), namespace=namespace)
        return [self._chunk(i, dict(res.vectors[i].metadata or {})) for i in ids if i in res.vectors]

    def namespaces(self) -> list[str]:
        try:
            stats = self._idx().describe_index_stats()
        except StoreError:
            return []
        return sorted(n for n, s in (stats.namespaces or {}).items() if s.vector_count)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        idx = self._idx()
        for page in idx.list(namespace=namespace):
            res = idx.fetch(ids=list(page), namespace=namespace)
            for vid, v in res.vectors.items():
                yield self._chunk(vid, dict(v.metadata or {})), list(v.values)
