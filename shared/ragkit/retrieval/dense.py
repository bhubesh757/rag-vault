"""Dense retrieval: embed the query, search the vector store (filter applied inside the store)."""
from __future__ import annotations

from ..embeddings.base import Embedder
from ..models import SearchHit
from ..vectorstores.base import Filter, VectorStore


class DenseRetriever:
    """Embedding-similarity retriever over one namespace of a vector store."""

    def __init__(self, store: VectorStore, embedder: Embedder, namespace: str = "default") -> None:
        self.store = store
        self.embedder = embedder
        self.namespace = namespace

    def search(self, query: str, k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str | None = None) -> list[SearchHit]:
        vec = self.embedder.embed_query(query)
        hits = self.store.search(vec, k=k, filter=filter, namespace=namespace or self.namespace)
        for h in hits:
            h.retriever = "dense"
        return hits
