"""End-to-end RAG pipeline: ingest -> chunk -> embed -> store; retrieve -> rerank -> generate.

    from ragkit.pipeline import RAGPipeline
    rag = RAGPipeline.mock()                       # hash embeddings, memory store, MockLLM
    report = rag.ingest(["docs/"], tenant="acme")
    answer = rag.query("What is the refund window?", tenant="acme", user_groups=["support"])
    print(answer.answer, [c.source for c in answer.citations])

Security is built in: ``tenant`` and ``user_groups`` are turned into a mandatory
metadata filter (:func:`ragkit.security.acl.filter_for_user`) that callers cannot
widen, hits are re-checked after retrieval, ingested documents are scanned for
prompt injection (and quarantined when ``security.quarantine_injection``), and
re-ingesting a document replaces its chunks instead of duplicating them.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from .chunking.strategies import chunk_document
from .embeddings import get_embedder
from .embeddings.base import Embedder
from .errors import ConfigError
from .generation import generate_answer, stream_answer
from .ingestion.loaders import load_path
from .llm import get_llm
from .llm.base import IDK, LLM
from .log import get_logger
from .models import Answer, Chunk, Document, IngestReport, RAGConfig, SearchHit
from .retrieval.bm25 import BM25Index
from .retrieval.context import contextualize, expand_to_parents
from .retrieval.dense import DenseRetriever
from .retrieval.hybrid import reciprocal_rank_fusion, weighted_fusion
from .retrieval.query import multi_query, rewrite
from .retrieval.rerank import Reranker, get_reranker
from .security.acl import can_read, filter_for_user
from .security.injection import scan as scan_injection
from .security.pii import redact
from .vectorstores import get_store
from .vectorstores.base import Filter, VectorStore

log = get_logger("pipeline")

__all__ = ["RAGPipeline", "IngestReport"]


class RAGPipeline:
    """Configurable RAG pipeline. Pass ready-made components to override the config's choices."""

    def __init__(self, config: RAGConfig | None = None, embedder: Embedder | None = None,
                 store: VectorStore | None = None, llm: LLM | None = None, reranker: Reranker | None = None) -> None:
        self.config = config or RAGConfig()
        self.embedder = embedder or get_embedder(self.config.embedding)
        self.store = store or get_store(self.config.store)
        self.llm = llm or get_llm(self.config.generation)
        r = self.config.retrieval
        self.reranker = reranker if reranker is not None else get_reranker(r.rerank, llm=self.llm,
                                                                           model=r.rerank_model)
        self._bm25: dict[str, BM25Index] = {}
        self._docs: dict[str, dict[str, tuple[str | None, list[str]]]] = {}  # ns -> doc_id -> (tenant, chunk ids)
        self._parents: dict[str, dict[str, Chunk]] = {}
        self._lock = threading.RLock()
        self._audit = None
        if self.config.security.audit_log:
            from .security.audit import AuditLog
            self._audit = AuditLog(self.config.security.audit_log)

    # ------------------------------------------------------------ constructors
    @classmethod
    def mock(cls, **overrides: Any) -> "RAGPipeline":
        """Everything mock: hash embeddings, in-memory store, extractive MockLLM. No network, no keys.

        ``overrides`` are config sections as dicts, e.g. ``RAGPipeline.mock(retrieval={"mode": "bm25"})``.
        """
        return cls(RAGConfig.from_dict(overrides) if overrides else RAGConfig.mock())

    @classmethod
    def from_config(cls, path: str | Path, **kw: Any) -> "RAGPipeline":
        """Build from a JSON (or YAML) config file."""
        return cls(RAGConfig.from_file(path), **kw)

    # ------------------------------------------------------------ ingestion
    def _load(self, paths_or_docs: Any, report: IngestReport) -> list[Document]:
        items: Iterable[Any] = [paths_or_docs] if isinstance(paths_or_docs, (str, Path, Document)) else paths_or_docs
        docs: list[Document] = []
        allow = self.config.security.source_allowlist
        for item in items:
            if isinstance(item, Document):
                docs.append(item)
                continue
            if allow:
                from .security.sources import validate_source
                chk = validate_source(str(item), allow)
                if not chk.allowed:
                    report.skipped.append(str(item))
                    report.warnings.append(f"{item}: source not allowed ({chk.reason})")
                    continue
            docs.extend(load_path(item))
            report.warnings.extend(getattr(load_path, "errors", []))
        return docs

    def _prepare(self, doc: Document, tenant: str | None, acl: list[str] | None,
                 report: IngestReport) -> Document | None:
        sec = self.config.security
        md = dict(doc.metadata)
        if tenant is not None:
            md["tenant"] = tenant
        if acl is not None:
            md["acl"] = list(acl)
        elif not md.get("acl"):
            md["acl"] = list(sec.default_acl)
        elif isinstance(md["acl"], str):
            md["acl"] = [md["acl"]]
        text = doc.text
        if sec.scan_injection:
            high = [f for f in scan_injection(text) if f.severity == "high"]
            if high:
                md["injection_findings"] = [f.kind for f in high]
                if sec.quarantine_injection:
                    report.quarantined.append(doc.source)
                    report.warnings.append(f"{doc.source}: quarantined ({', '.join(md['injection_findings'])})")
                    return None
        if sec.redact_pii:
            text = redact(text)
        if not text.strip():
            report.skipped.append(doc.source)
            return None
        return doc.model_copy(update={"text": text, "metadata": md})

    def _owner_conflict(self, doc: Document, namespace: str) -> bool:
        """True when ``doc.id`` already belongs to another tenant (never overwrite across tenants)."""
        known = self._docs.get(namespace, {}).get(doc.id)
        return known is not None and known[0] != doc.metadata.get("tenant")

    def _chunk(self, doc: Document) -> tuple[list[Chunk], list[Chunk]]:
        c = self.config.chunking
        opts = {"size": c.size, "overlap": min(c.overlap, c.size - 1), **c.options}
        chunks = chunk_document(doc, c.strategy, **opts)
        parents = [ch for ch in chunks if ch.metadata.get("is_parent")]
        return [ch for ch in chunks if not ch.metadata.get("is_parent")], parents

    def _embed(self, chunks: list[Chunk]) -> list[list[float]]:
        texts = [contextualize(c) if self.config.chunking.contextual_headers else c.text for c in chunks]
        bs = self.config.embedding.batch_size
        out: list[list[float]] = []
        for i in range(0, len(texts), bs):
            out.extend(self.embedder.embed(texts[i:i + bs]))
        return out

    def ingest(self, paths_or_docs: Any, namespace: str = "default", tenant: str | None = None,
               acl: list[str] | None = None) -> IngestReport:
        """Load, scan, chunk, embed and upsert documents. Re-ingesting a document replaces its chunks.

        ``paths_or_docs``: a path, a :class:`Document`, or a list of either (directories are walked).
        ``tenant`` and ``acl`` are stamped on every document and chunk.
        """
        t0 = time.perf_counter()
        report = IngestReport(namespace=namespace)
        docs = self._load(paths_or_docs, report)
        with self._lock:
            index = self._index(namespace)
            parents = self._parents.setdefault(namespace, {})
            for raw in docs:
                doc = self._prepare(raw, tenant, acl, report)
                if doc is None:
                    continue
                if self._owner_conflict(doc, namespace):
                    report.skipped.append(doc.source)
                    report.warnings.append(f"{doc.source}: document id '{doc.id}' belongs to another tenant")
                    continue
                chunks, par = self._chunk(doc)
                if not chunks:
                    report.skipped.append(doc.source)
                    continue
                docs_ns = self._docs.setdefault(namespace, {})
                if doc.id in docs_ns:  # replace the previous version of this document
                    old_ids = docs_ns[doc.id][1]
                    self.store.delete(old_ids, namespace)
                    index.remove(old_ids)
                else:  # unknown here, but a persisted/remote store may still hold it
                    self.store.delete_where({"doc_id": doc.id}, namespace)
                for pid in [p for p, c in parents.items() if c.doc_id == doc.id]:
                    del parents[pid]
                self.store.upsert(chunks, self._embed(chunks), namespace)
                index.add(chunks)
                docs_ns[doc.id] = (doc.metadata.get("tenant"), [c.id for c in chunks])
                parents.update({p.id: p for p in par})
                report.documents += 1
                report.chunks += len(chunks)
                report.doc_ids.append(doc.id)
        report.seconds = round(time.perf_counter() - t0, 4)
        if self._audit:
            self._audit.record("ingest", namespace=namespace, tenant=tenant, documents=report.documents,
                               chunks=report.chunks, quarantined=len(report.quarantined))
        log.info("ingested %d docs / %d chunks into %s", report.documents, report.chunks, namespace)
        return report

    def _index(self, namespace: str) -> BM25Index:
        """BM25 index for a namespace, rebuilt from the store on first use (e.g. after loading a saved store)."""
        if namespace not in self._bm25:
            try:
                existing = self.store.chunks(namespace)
            except Exception:  # noqa: BLE001 - remote stores may not support export
                existing = []
            self._bm25[namespace] = BM25Index(existing)
            docs: dict[str, tuple[str | None, list[str]]] = {}
            for c in existing:
                docs.setdefault(c.doc_id, (c.metadata.get("tenant"), []))[1].append(c.id)
            self._docs[namespace] = docs
        return self._bm25[namespace]

    def delete_document(self, doc_id: str, namespace: str = "default", tenant: str | None = None) -> int:
        """Remove a document's chunks (only within ``tenant`` when given)."""
        flt: Filter = {"doc_id": doc_id, **({"tenant": tenant} if tenant else {})}
        with self._lock:
            idx = self._index(namespace)
            known = self._docs.get(namespace, {}).get(doc_id)
            if known is not None and tenant is not None and known[0] != tenant:
                return 0
            n = self.store.delete_where(flt, namespace)
            if known is not None:
                idx.remove(known[1])
                del self._docs[namespace][doc_id]
        return n

    # ------------------------------------------------------------ retrieval
    def _filter(self, flt: Filter | None, tenant: str | None, user_groups: list[str] | None) -> Filter | None:
        f = filter_for_user(user_groups, tenant, base=flt) if (tenant is not None or user_groups is not None) \
            else dict(flt or {})
        return f or None

    def _first_stage(self, query: str, n: int, flt: Filter | None, namespace: str) -> list[SearchHit]:
        r = self.config.retrieval
        dense = lambda: DenseRetriever(self.store, self.embedder, namespace).search(query, k=n, filter=flt)  # noqa: E731
        sparse = lambda: self._index(namespace).search(query, k=n, filter=flt)  # noqa: E731
        if r.mode == "dense":
            return dense()
        if r.mode == "bm25":
            return sparse()
        lists = [dense(), sparse()]
        return reciprocal_rank_fusion(lists, weights=r.weights) if r.fusion == "rrf" else weighted_fusion(lists,
                                                                                                         r.weights)

    def retrieve(self, question: str, k: int | None = None, filter: Filter | None = None,  # noqa: A002
                 namespace: str = "default", user_groups: list[str] | None = None,
                 tenant: str | None = None) -> list[SearchHit]:
        """Top-``k`` hits for ``question`` (query transforms, first stage, rerank, ACL re-check, parent expansion)."""
        if not question or not question.strip():
            raise ConfigError("question is empty")
        r = self.config.retrieval
        k = k or r.k
        flt = self._filter(filter, tenant, user_groups)
        tenant_req = (flt or {}).get("tenant") if tenant is None else tenant
        query = rewrite(question, llm=self.llm) if r.query_rewrite else question
        queries = multi_query(query, n=r.multi_query, llm=self.llm) if r.multi_query else [query]
        n = max(k, r.candidates)
        with self._lock:
            lists = [self._first_stage(q, n, flt, namespace) for q in queries]
        hits = lists[0] if len(lists) == 1 else reciprocal_rank_fusion(lists)[:n]
        if r.min_score > 0:
            hits = [h for h in hits if h.score >= r.min_score]
        # defence in depth: whatever the backend did with the filter, never return a foreign chunk
        hits = [h for h in hits if can_read(h.chunk, user_groups, tenant_req if isinstance(tenant_req, str) else None)]
        if self.reranker is not None:
            hits = self.reranker.rerank(question, hits, top_k=None)
        if r.expand_parents and self._parents.get(namespace):
            hits = expand_to_parents(hits, self._parents[namespace])
        hits = hits[:k]
        for i, h in enumerate(hits):
            h.rank = i
        return hits

    # ------------------------------------------------------------ generation
    def _guard_query(self, question: str) -> Answer | None:
        if not self.config.security.block_query_injection:
            return None
        found = [f for f in scan_injection(question) if f.severity == "high"]
        if found:
            if self._audit:
                self._audit.record("query_blocked", reason=found[0].kind)
            return Answer(question=question, answer="The request was blocked by the prompt-injection policy.",
                          flags=["blocked:" + found[0].kind])
        return None

    def query(self, question: str, filter: Filter | None = None, namespace: str = "default",  # noqa: A002
              user_groups: list[str] | None = None, tenant: str | None = None, k: int | None = None) -> Answer:
        """Retrieve and answer with citations. Answers "I don't know ..." when the context lacks the answer."""
        t0 = time.perf_counter()
        blocked = self._guard_query(question)
        if blocked is not None:
            return blocked
        hits = self.retrieve(question, k=k, filter=filter, namespace=namespace, user_groups=user_groups,
                             tenant=tenant)
        g, r = self.config.generation, self.config.retrieval
        ans = generate_answer(question, hits, self.llm, max_context_tokens=r.max_context_tokens,
                              max_tokens=g.max_tokens, system=g.system_prompt, use_compress=r.compress,
                              prices=g.prices, started=t0)
        if self._audit:
            self._audit.record("query", namespace=namespace, tenant=tenant, groups=user_groups,
                               chunks=[h.chunk.id for h in ans.hits], answered=IDK not in ans.answer,
                               latency_ms=ans.latency_ms)
        return ans

    def stream(self, question: str, filter: Filter | None = None, namespace: str = "default",  # noqa: A002
               user_groups: list[str] | None = None, tenant: str | None = None, k: int | None = None,
               include_answer: bool = False) -> Iterator[Any]:
        """Yield answer text pieces; with ``include_answer`` the last item is the final :class:`Answer`."""
        t0 = time.perf_counter()
        blocked = self._guard_query(question)
        if blocked is not None:
            yield blocked.answer
            if include_answer:
                yield blocked
            return
        hits = self.retrieve(question, k=k, filter=filter, namespace=namespace, user_groups=user_groups,
                             tenant=tenant)
        g, r = self.config.generation, self.config.retrieval
        for item in stream_answer(question, hits, self.llm, max_context_tokens=r.max_context_tokens,
                                  max_tokens=g.max_tokens, system=g.system_prompt, use_compress=r.compress,
                                  prices=g.prices, started=t0):
            if isinstance(item, str) or include_answer:
                yield item

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Persist the vector store (BM25 is rebuilt from it on load)."""
        self.store.save(path)

    def load(self, path: str | Path) -> "RAGPipeline":
        """Load a saved vector store and reset derived indexes."""
        self.store.load(path)
        with self._lock:
            self._bm25.clear()
            self._docs.clear()
        return self

    def stats(self, namespace: str = "default") -> dict[str, Any]:
        """Counts and component names, for health checks and CLIs."""
        return {"namespace": namespace, "chunks": self.store.count(namespace), "embedder": self.embedder.name,
                "store": type(self.store).__name__, "llm": getattr(self.llm, "name", type(self.llm).__name__),
                "retrieval": self.config.retrieval.mode, "rerank": self.config.retrieval.rerank}

    def __repr__(self) -> str:
        return f"RAGPipeline({self.stats()})"

