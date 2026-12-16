"""Vector stores with one interface: memory, faiss, chroma, qdrant, pgvector, pinecone, weaviate."""
from __future__ import annotations

from typing import Any

from ..errors import ConfigError
from .base import VectorStore, matches_filter, validate_filter
from .memory import InMemoryStore

BACKENDS = ("memory", "faiss", "chroma", "qdrant", "pgvector", "pinecone", "weaviate")


def get_store(cfg_or_name: Any = "memory", **kw: Any) -> VectorStore:
    """Build a store from a backend name or a ``StoreConfig`` (``backend``, ``path``, ``collection``, ``options``)."""
    if hasattr(cfg_or_name, "backend"):
        cfg = cfg_or_name
        name = cfg.backend
        kw = {"path": cfg.path, "collection": cfg.collection, **cfg.options, **kw}
    else:
        name = str(cfg_or_name)
    name = name.lower()
    path = kw.pop("path", None)
    collection = kw.pop("collection", "ragkit")
    if name == "memory":
        return InMemoryStore(path=path)
    if name == "faiss":
        from .faiss_store import FaissStore
        return FaissStore(path=path, **kw)
    if name == "chroma":
        from .chroma_store import ChromaStore
        return ChromaStore(path=path, collection=collection, **kw)
    if name == "qdrant":
        from .qdrant_store import QdrantStore
        return QdrantStore(path=path, collection=collection, **kw)
    if name == "pgvector":
        from .pgvector_store import PgVectorStore
        return PgVectorStore(table=kw.pop("table", collection.replace("-", "_")), **kw)
    if name == "pinecone":
        from .pinecone_store import PineconeStore
        return PineconeStore(index=kw.pop("index", collection), **kw)
    if name == "weaviate":
        from .weaviate_store import WeaviateStore
        return WeaviateStore(collection=collection, **kw)
    raise ConfigError(f"unknown vector store backend '{name}'. Choose from: {', '.join(BACKENDS)}")


__all__ = ["VectorStore", "InMemoryStore", "get_store", "matches_filter", "validate_filter", "BACKENDS"]
