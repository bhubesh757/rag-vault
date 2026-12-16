"""Weaviate store (``weaviate-client`` v4). One collection per namespace (``{Collection}_{namespace}``).

Vectors are supplied by ragkit (no vectorizer). Scalar and string-list metadata keys
become ``m_<key>`` properties for native filtering (``contains_any`` matches both
text and text[] properties); the full metadata is kept as JSON in ``metadata_json``.
Connection: ``WEAVIATE_URL`` (+ ``WEAVIATE_API_KEY`` for Weaviate Cloud) or local.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any, Iterator

from .._optional import require
from ..errors import StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, matches_filter, validate_filter

_NS_UUID = uuid.UUID("2c9a8f8e-41f4-4d55-9d56-7d0a3c2b5e10")
_PROP = re.compile(r"[^0-9A-Za-z_]")


def _prop(key: str) -> str:
    return "m_" + _PROP.sub("_", key)


class WeaviateStore(VectorStore):
    backend = "weaviate"

    def __init__(self, url: str | None = None, api_key: str | None = None, collection: str = "Ragkit",
                 client: Any = None, **_: Any) -> None:
        self.w = require("weaviate", "weaviate-client", "the Weaviate vector store")
        self.cls = require("weaviate.classes", "weaviate-client")
        url = url or os.environ.get("WEAVIATE_URL")
        key = api_key or os.environ.get("WEAVIATE_API_KEY")
        if client is not None:
            self.client = client
        elif url and key:
            self.client = self.w.connect_to_weaviate_cloud(cluster_url=url, auth_credentials=self.cls.init.Auth.api_key(key))
        elif url:
            from urllib.parse import urlparse
            u = urlparse(url)
            self.client = self.w.connect_to_local(host=u.hostname or "localhost", port=u.port or 8080)
        else:
            self.client = self.w.connect_to_local()
        base = _PROP.sub("_", collection) or "Ragkit"
        self.prefix = base[0].upper() + base[1:]

    def _name(self, namespace: str) -> str:
        return f"{self.prefix}_{_PROP.sub('_', namespace)}"

    def _col(self, namespace: str, create: bool = False) -> Any:
        name = self._name(namespace)
        if not self.client.collections.exists(name):
            if not create:
                return None
            cfg = self.cls.config.Configure
            try:
                self.client.collections.create(name, vector_config=cfg.Vectors.self_provided())
            except (AttributeError, TypeError):  # weaviate-client < 4.16
                self.client.collections.create(name, vectorizer_config=cfg.Vectorizer.none())
        return self.client.collections.get(name)

    def _props(self, c: Chunk) -> dict[str, Any]:
        props: dict[str, Any] = {"chunk_id": c.id, "doc_id": c.doc_id, "text": c.text, "index": c.index,
                                 "start": c.start, "end": c.end, "parent_id": c.parent_id or "",
                                 "metadata_json": json.dumps(c.metadata, default=str)}
        for k, v in c.metadata.items():
            if isinstance(v, (str, bool, int, float)) or (isinstance(v, list) and v and all(isinstance(x, str) for x in v)):
                props[_prop(k)] = v
        return props

    @staticmethod
    def _chunk(p: dict[str, Any]) -> Chunk:
        return Chunk(id=p["chunk_id"], doc_id=p.get("doc_id", ""), text=p.get("text", ""), index=int(p.get("index", 0)),
                     start=int(p.get("start", 0)), end=int(p.get("end", 0)), parent_id=p.get("parent_id") or None,
                     metadata=json.loads(p.get("metadata_json") or "{}"))

    def _filter(self, flt: Filter) -> Any:
        F = self.cls.query.Filter
        parts = []
        for k, want in flt.items():
            vals = list(want) if isinstance(want, (list, tuple, set)) else [want]
            if all(isinstance(v, str) for v in vals):
                parts.append(F.by_property(_prop(k)).contains_any(vals))
            else:
                parts.append(F.any_of([F.by_property(_prop(k)).equal(v) for v in vals]) if len(vals) > 1
                             else F.by_property(_prop(k)).equal(vals[0]))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else F.all_of(parts)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        col = self._col(namespace, create=True)
        with col.batch.fixed_size(batch_size=100) as batch:
            for c, v in zip(chunks, vectors):
                batch.add_object(properties=self._props(c), uuid=str(uuid.uuid5(_NS_UUID, c.id)),
                                 vector=list(map(float, v)))
        failed = col.batch.failed_objects
        if failed:
            raise StoreError(f"weaviate: {len(failed)} objects failed, first: {failed[0].message}")
        return len(chunks)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        col = self._col(namespace)
        if col is None:
            return 0
        n = 0
        for i in ids:
            if col.data.delete_by_id(str(uuid.uuid5(_NS_UUID, i))):
                n += 1
        return n

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        col = self._col(namespace)
        if col is None:
            return 0
        res = col.data.delete_many(where=self._filter(flt))
        return int(getattr(res, "successful", 0))

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        col = self._col(namespace)
        if col is None or k <= 0:
            return []
        res = col.query.near_vector(near_vector=list(map(float, vector)), limit=k, filters=self._filter(flt),
                                    return_metadata=self.cls.query.MetadataQuery(distance=True))
        out = []
        for o in res.objects:
            c = self._chunk(o.properties)
            if flt and not matches_filter(c.metadata, flt):
                continue
            out.append(hit(c, 1.0 - float(o.metadata.distance or 0.0), len(out)))
        return out

    def count(self, namespace: str = "default") -> int:
        col = self._col(namespace)
        return int(col.aggregate.over_all(total_count=True).total_count) if col is not None else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        col = self._col(namespace)
        if col is None:
            return []
        out = []
        for i in ids:
            o = col.query.fetch_object_by_id(str(uuid.uuid5(_NS_UUID, i)))
            if o is not None:
                out.append(self._chunk(o.properties))
        return out

    def namespaces(self) -> list[str]:
        names = self.client.collections.list_all(simple=True)
        return sorted(n[len(self.prefix) + 1:] for n in names if n.startswith(self.prefix + "_"))

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        col = self._col(namespace)
        if col is None:
            return
        for o in col.iterator(include_vector=True):
            vec = o.vector.get("default") if isinstance(o.vector, dict) else o.vector
            yield self._chunk(o.properties), [float(x) for x in (vec or [])]

    def close(self) -> None:
        self.client.close()
