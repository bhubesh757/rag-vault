"""Qdrant store: local embedded mode (``path=`` or ``location=":memory:"``) or a server (``url=``).

One collection per namespace (``{collection}__{namespace}``), cosine distance.
Payload: ``{chunk_id, doc_id, text, index, start, end, parent_id, metadata}``;
filters become native ``FieldCondition`` on ``metadata.<key>`` (``MatchValue`` /
``MatchAny``), which also match inside list payloads, so filtering happens in the
engine before top-k. A keyword payload index on ``metadata.tenant`` is created on
servers for fast multi-tenant filtering.
"""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

from .._optional import require
from ..errors import StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, matches_filter, validate_filter

_NS_UUID = uuid.UUID("6f0e3c1a-2f6b-4a52-9a37-6d1f1a0b7c11")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be UUIDs or unsigned ints: derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(_NS_UUID, chunk_id))


class QdrantStore(VectorStore):
    backend = "qdrant"

    def __init__(self, path: str | Path | None = None, collection: str = "ragkit", url: str | None = None,
                 api_key: str | None = None, location: str | None = None, client: Any = None,
                 tenant_index: bool = True) -> None:
        qc = require("qdrant_client", "qdrant-client", "the Qdrant vector store")
        self.models = require("qdrant_client.models", "qdrant-client")
        url = url or os.environ.get("QDRANT_URL")
        if client is not None:
            self.client = client
        elif url:
            self.client = qc.QdrantClient(url=url, api_key=api_key or os.environ.get("QDRANT_API_KEY"))
        elif path:
            self.client = qc.QdrantClient(path=str(path))
        else:
            self.client = qc.QdrantClient(location=location or ":memory:")
        self.local = not url and client is None
        self.prefix = re.sub(r"[^A-Za-z0-9_-]", "_", collection) or "ragkit"
        self.tenant_index = tenant_index
        self.path = path
        self._known: set[str] = set()

    def _name(self, namespace: str) -> str:
        return f"{self.prefix}__{re.sub(r'[^A-Za-z0-9_-]', '_', namespace)}"

    def _exists(self, name: str) -> bool:
        if name in self._known:
            return True
        ok = bool(self.client.collection_exists(name))
        if ok:
            self._known.add(name)
        return ok

    def _ensure(self, namespace: str, dim: int) -> str:
        m = self.models
        name = self._name(namespace)
        if not self._exists(name):
            self.client.create_collection(name, vectors_config=m.VectorParams(size=dim, distance=m.Distance.COSINE))
            if self.tenant_index and not self.local:
                try:
                    self.client.create_payload_index(name, field_name="metadata.tenant",
                                                     field_schema=m.PayloadSchemaType.KEYWORD)
                except Exception:  # noqa: BLE001 - index is an optimisation
                    pass
            self._known.add(name)
        else:
            info = self.client.get_collection(name)
            size = info.config.params.vectors.size  # type: ignore[union-attr]
            if size != dim:
                raise StoreError(f"collection {name} holds {size}-d vectors; got {dim}-d")
        return name

    def _filter(self, flt: Filter) -> Any:
        if not flt:
            return None
        m = self.models
        must = []
        for k, want in flt.items():
            key = f"metadata.{k}"
            if isinstance(want, (list, tuple, set)):
                vals = list(want)
                if all(isinstance(v, str) for v in vals) or all(isinstance(v, int) and not isinstance(v, bool)
                                                                for v in vals):
                    must.append(m.FieldCondition(key=key, match=m.MatchAny(any=vals)))
                else:
                    must.append(m.Filter(should=[m.FieldCondition(key=key, match=m.MatchValue(value=v)) for v in vals]))
            else:
                must.append(m.FieldCondition(key=key, match=m.MatchValue(value=want)))
        return m.Filter(must=must)

    @staticmethod
    def _payload(c: Chunk) -> dict[str, Any]:
        return {"chunk_id": c.id, "doc_id": c.doc_id, "text": c.text, "index": c.index, "start": c.start,
                "end": c.end, "parent_id": c.parent_id, "metadata": c.metadata}

    @staticmethod
    def _chunk(p: dict[str, Any]) -> Chunk:
        return Chunk(id=p["chunk_id"], doc_id=p.get("doc_id", ""), text=p.get("text", ""), index=p.get("index", 0),
                     start=p.get("start", 0), end=p.get("end", 0), parent_id=p.get("parent_id"),
                     metadata=p.get("metadata") or {})

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        name = self._ensure(namespace, len(vectors[0]))
        m = self.models
        pts = [m.PointStruct(id=point_id(c.id), vector=list(map(float, v)), payload=self._payload(c))
               for c, v in zip(chunks, vectors)]
        for i in range(0, len(pts), 256):
            self.client.upsert(name, points=pts[i:i + 256], wait=True)
        return len(pts)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        name = self._name(namespace)
        if not ids or not self._exists(name):
            return 0
        found = self.client.retrieve(name, ids=[point_id(i) for i in ids], with_payload=False)
        self.client.delete(name, points_selector=self.models.PointIdsList(points=[point_id(i) for i in ids]), wait=True)
        return len(found)

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        name = self._name(namespace)
        if not self._exists(name):
            return 0
        n = self.client.count(name, count_filter=self._filter(flt), exact=True).count
        self.client.delete(name, points_selector=self.models.FilterSelector(filter=self._filter(flt)), wait=True)
        return int(n)

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        name = self._name(namespace)
        if k <= 0 or not self._exists(name):
            return []
        res = self.client.query_points(name, query=list(map(float, vector)), query_filter=self._filter(flt),
                                       limit=k, with_payload=True)
        out = []
        for p in res.points:
            c = self._chunk(p.payload or {})
            if flt and not matches_filter(c.metadata, flt):  # defence in depth
                continue
            out.append(hit(c, float(p.score), len(out)))
        return out

    def count(self, namespace: str = "default") -> int:
        name = self._name(namespace)
        return int(self.client.count(name, exact=True).count) if self._exists(name) else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        name = self._name(namespace)
        if not ids or not self._exists(name):
            return []
        pts = self.client.retrieve(name, ids=[point_id(i) for i in ids], with_payload=True)
        by = {p.payload["chunk_id"]: self._chunk(p.payload) for p in pts if p.payload}
        return [by[i] for i in ids if i in by]

    def namespaces(self) -> list[str]:
        out = []
        for c in self.client.get_collections().collections:
            if c.name.startswith(self.prefix + "__") and self.client.count(c.name, exact=True).count:
                out.append(c.name[len(self.prefix) + 2:])
        return sorted(out)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        name = self._name(namespace)
        if not self._exists(name):
            return
        offset = None
        while True:
            pts, offset = self.client.scroll(name, limit=256, offset=offset, with_payload=True, with_vectors=True)
            for p in pts:
                yield self._chunk(p.payload or {}), [float(x) for x in p.vector]  # type: ignore[union-attr]
            if offset is None:
                break

    def save(self, path: str | Path | None = None) -> None:
        if path is None or (self.path and Path(path) == Path(self.path)):
            return  # local path mode and servers persist on their own
        super().save(path)

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass
