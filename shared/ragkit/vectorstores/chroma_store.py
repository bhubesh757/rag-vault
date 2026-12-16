"""ChromaDB store (persistent local or in-process ephemeral; ``host=`` for a Chroma server).

One collection per namespace (``{collection}-{namespace}``), cosine space, no
server-side embedding function (ragkit supplies vectors). Chroma metadata cannot
hold lists, so a list value such as ``acl=["hr","all"]`` is stored as JSON plus
one boolean flag per element (``acl__hr=True``); filters match either form natively
in the ``where`` clause.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from .._optional import require
from ..errors import StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, matches_filter, validate_filter

_SCALAR = (str, int, float, bool)


def _flatten(md: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in md.items():
        if v is None:
            continue
        if isinstance(v, _SCALAR):
            out[k] = v
        elif isinstance(v, (list, tuple, set)):
            vals = list(v)
            out[f"{k}__json"] = json.dumps(vals, default=str)
            for x in vals:
                if isinstance(x, _SCALAR):
                    out[f"{k}__{x}"] = True
        else:
            out[f"{k}__json"] = json.dumps(v, default=str)
    return out


def _unflatten(md: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    flags = set()
    for k, v in md.items():
        if k.endswith("__json"):
            out[k[:-6]] = json.loads(v)
            flags.add(k[:-6])
    for k, v in md.items():
        if k.endswith("__json") or any(k.startswith(f + "__") for f in flags) or k.startswith("_rk_"):
            continue
        out[k] = v
    return out


def _where(flt: Filter) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    for k, want in flt.items():
        vals = list(want) if isinstance(want, (list, tuple, set)) else [want]
        ors: list[dict[str, Any]] = [{k: {"$in": vals}}] if len({type(v) for v in vals}) == 1 else \
            [{k: {"$eq": v}} for v in vals]
        ors += [{f"{k}__{v}": {"$eq": True}} for v in vals]
        clauses.append(ors[0] if len(ors) == 1 else {"$or": ors})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaStore(VectorStore):
    backend = "chroma"

    def __init__(self, path: str | Path | None = None, collection: str = "ragkit", host: str | None = None,
                 port: int = 8000, client: Any = None) -> None:
        chromadb = require("chromadb", "chromadb", "the Chroma vector store")
        if client is not None:
            self.client = client
        elif host:
            self.client = chromadb.HttpClient(host=host, port=port)
        elif path:
            self.client = chromadb.PersistentClient(path=str(path))
        else:
            self.client = chromadb.EphemeralClient()
        self.prefix = re.sub(r"[^A-Za-z0-9_-]", "-", collection)[:40] or "ragkit"
        self.path = path
        self._cols: dict[str, Any] = {}

    def _name(self, namespace: str) -> str:
        ns = re.sub(r"[^A-Za-z0-9_-]", "-", namespace)
        name = f"{self.prefix}-{ns}"[:63]
        return name if len(name) >= 3 else name + "---"

    def _col(self, namespace: str, create: bool = True) -> Any:
        if namespace in self._cols:
            return self._cols[namespace]
        name = self._name(namespace)
        try:
            if create:
                try:
                    col = self.client.get_or_create_collection(
                        name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
                        metadata={"ragkit_namespace": namespace})
                except TypeError:  # older chromadb (<1.0)
                    col = self.client.get_or_create_collection(
                        name, metadata={"hnsw:space": "cosine", "ragkit_namespace": namespace},
                        embedding_function=None)
            else:
                col = self.client.get_collection(name, embedding_function=None)
        except Exception as exc:  # noqa: BLE001
            if not create:
                return None
            raise StoreError(f"chroma: cannot open collection {name}: {exc}") from exc
        self._cols[namespace] = col
        return col

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        col = self._col(namespace)
        metas = []
        for c in chunks:
            md = _flatten(c.metadata)
            md.update({"_rk_doc_id": c.doc_id, "_rk_index": c.index, "_rk_start": c.start, "_rk_end": c.end})
            if c.parent_id:
                md["_rk_parent_id"] = c.parent_id
            metas.append(md)
        for i in range(0, len(chunks), 1000):
            col.upsert(ids=[c.id for c in chunks[i:i + 1000]], embeddings=vectors[i:i + 1000],
                       documents=[c.text for c in chunks[i:i + 1000]], metadatas=metas[i:i + 1000])
        return len(chunks)

    @staticmethod
    def _chunk(cid: str, text: str, md: dict[str, Any]) -> Chunk:
        return Chunk(id=cid, doc_id=md.get("_rk_doc_id", ""), text=text or "", index=int(md.get("_rk_index", 0)),
                     start=int(md.get("_rk_start", 0)), end=int(md.get("_rk_end", 0)),
                     parent_id=md.get("_rk_parent_id"), metadata=_unflatten(md))

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        col = self._col(namespace, create=False)
        if col is None or not ids:
            return 0
        n = len(col.get(ids=ids, include=[])["ids"])
        col.delete(ids=ids)
        return n

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        col = self._col(namespace, create=False)
        if col is None:
            return 0
        ids = col.get(where=_where(flt), include=[])["ids"]
        if ids:
            col.delete(ids=ids)
        return len(ids)

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        col = self._col(namespace, create=False)
        if col is None or k <= 0:
            return []
        n = col.count()
        if n == 0:
            return []
        res = col.query(query_embeddings=[list(map(float, vector))], n_results=min(k, n), where=_where(flt),
                        include=["documents", "metadatas", "distances"])
        out = []
        for cid, doc, md, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            c = self._chunk(cid, doc, md or {})
            if flt and not matches_filter(c.metadata, flt):  # defence in depth
                continue
            out.append(hit(c, 1.0 - float(dist), len(out)))
        return out

    def count(self, namespace: str = "default") -> int:
        col = self._col(namespace, create=False)
        return int(col.count()) if col is not None else 0

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        col = self._col(namespace, create=False)
        if col is None or not ids:
            return []
        res = col.get(ids=ids, include=["documents", "metadatas"])
        by = {cid: self._chunk(cid, d, m or {}) for cid, d, m in zip(res["ids"], res["documents"], res["metadatas"])}
        return [by[i] for i in ids if i in by]

    def namespaces(self) -> list[str]:
        out = []
        for col in self.client.list_collections():
            name = col if isinstance(col, str) else col.name
            if not name.startswith(self.prefix + "-"):
                continue
            c = self.client.get_collection(name, embedding_function=None)
            ns = (c.metadata or {}).get("ragkit_namespace") or name[len(self.prefix) + 1:]
            if c.count():
                out.append(ns)
        return sorted(out)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        col = self._col(namespace, create=False)
        if col is None:
            return
        total = col.count()
        for off in range(0, total, 500):
            res = col.get(include=["documents", "metadatas", "embeddings"], limit=500, offset=off)
            for cid, d, m, e in zip(res["ids"], res["documents"], res["metadatas"], res["embeddings"]):
                yield self._chunk(cid, d, m or {}), [float(x) for x in e]

    def save(self, path: str | Path | None = None) -> None:
        if path is None or (self.path and Path(path) == Path(self.path)):
            return  # PersistentClient writes through
        super().save(path)
