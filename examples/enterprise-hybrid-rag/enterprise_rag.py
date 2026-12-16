"""Enterprise hybrid RAG: several sources with ACLs, BM25 + vector retrieval, metadata filters, reranking and a FastAPI app with API-key auth.

    from enterprise_rag import build_service, create_app
    svc = build_service(mock=True)
    app = create_app(svc, api_keys={"<key>": {"tenant": "northwind", "groups": ["hr"]}})

API keys are never stored in files: pass them in, or set RAG_API_KEYS to a JSON
object {"<key>": {"tenant": "...", "groups": [...]}} in the environment.
"""

import hmac
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _ensure_ragkit() -> None:
    candidates = []
    if os.environ.get("RAG_VAULT_HOME"):
        candidates.append(Path(os.environ["RAG_VAULT_HOME"]).expanduser() / "shared")
    candidates += [p / "shared" for p in HERE.parents]
    for c in candidates:
        if (c / "ragkit" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return


_ensure_ragkit()

from ragkit._optional import has  # noqa: E402
from ragkit.ingestion import load_path  # noqa: E402
from ragkit.models import Answer, RAGConfig  # noqa: E402
from ragkit.pipeline import RAGPipeline  # noqa: E402
from ragkit.security.audit import AuditLog  # noqa: E402

FILTER_KEYS = {"department", "source_system", "format"}


class EnterpriseRAG:
    """Pipeline + source registry + audit log."""

    def __init__(self, rag: RAGPipeline, tenant: str, audit: AuditLog | None = None) -> None:
        self.rag = rag
        self.tenant = tenant
        self.audit = audit
        self.sources: list[dict[str, Any]] = []

    def ingest_sources(self, spec_path: str | Path = HERE / "sources.json") -> dict[str, int]:
        """Load each source, stamp department/source_system/ACL metadata, ingest under the tenant.

        A more specific path listed later (a single file) overrides the folder entry's ACL.
        """
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        self.tenant = spec.get("tenant", self.tenant)
        by_source: dict[str, Any] = {}
        for s in spec["sources"]:
            p = (Path(spec_path).parent / s["path"]).resolve()
            for d in load_path(p):
                d.metadata.update({"department": s["department"], "source_system": s["source_system"],
                                   "acl": list(s["acl"])})
                by_source[d.source] = d
        docs = list(by_source.values())
        report = self.rag.ingest(docs, tenant=self.tenant)
        self.sources = spec["sources"]
        return {"documents": report.documents, "chunks": report.chunks, "quarantined": len(report.quarantined)}

    def ask(self, question: str, groups: list[str], tenant: str, filters: dict[str, Any] | None = None,
            k: int = 5) -> Answer:
        flt = {k_: v for k_, v in (filters or {}).items() if k_ in FILTER_KEYS} or None
        ans = self.rag.query(question, filter=flt, user_groups=groups, tenant=tenant, k=k)
        if self.audit:
            self.audit.record("query", tenant=tenant, groups=groups, filter=flt,
                              chunks=[h.chunk.id for h in ans.hits], answered=bool(ans.citations))
        return ans


def build_service(mock: bool = True, audit_path: str | None = None) -> EnterpriseRAG:
    """Hybrid (dense + BM25, RRF) retrieval with reranking: cross-encoder when installed and not mock, else lexical."""
    rerank = "cross-encoder" if (not mock and has("sentence_transformers")) else "lexical"
    cfg = RAGConfig.from_dict({
        "chunking": {"strategy": "markdown", "size": 600, "overlap": 0, "contextual_headers": True},
        "embedding": {"provider": "mock" if mock else os.environ.get("EMBEDDING_PROVIDER", "openai")},
        "store": {"backend": "memory"},
        "retrieval": {"mode": "hybrid", "fusion": "rrf", "k": 5, "candidates": 30, "rerank": rerank},
        "generation": {"provider": "mock" if mock else os.environ.get("LLM_PROVIDER", "openai")},
        "security": {"scan_injection": True, "quarantine_injection": True, "block_query_injection": True},
    })
    svc = EnterpriseRAG(RAGPipeline(cfg), tenant="northwind", audit=AuditLog(audit_path) if audit_path else None)
    svc.ingest_sources()
    return svc


def load_api_keys(api_keys: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    if api_keys is not None:
        return api_keys
    raw = os.environ.get("RAG_API_KEYS", "")
    if not raw:
        return {}
    try:
        keys = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"RAG_API_KEYS is not valid JSON: {exc}") from exc
    return keys


def create_app(svc: EnterpriseRAG, api_keys: dict[str, dict[str, Any]] | None = None) -> Any:
    """FastAPI app: GET /health, GET /v1/sources, POST /v1/query. Auth: X-API-Key -> tenant + groups."""
    from fastapi import Depends, FastAPI, Header, HTTPException
    from pydantic import BaseModel, Field

    keys = load_api_keys(api_keys)

    class QueryIn(BaseModel):
        question: str = Field(min_length=1, max_length=2000)
        filters: dict[str, str] = Field(default_factory=dict)
        k: int = Field(5, ge=1, le=20)

    def caller(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="missing X-API-Key")
        for key, ident in keys.items():
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                return ident
        raise HTTPException(status_code=401, detail="invalid API key")

    app = FastAPI(title="Enterprise hybrid RAG", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "chunks": svc.rag.store.count(), "retrieval": "hybrid+rerank"}

    @app.get("/v1/sources")
    def sources(ident: dict[str, Any] = Depends(caller)) -> dict[str, Any]:
        groups = set(ident.get("groups", [])) | {"all"}
        return {"sources": [{"department": s["department"], "source_system": s["source_system"]}
                            for s in svc.sources if groups & set(s["acl"])]}

    @app.post("/v1/query")
    def query(body: QueryIn, ident: dict[str, Any] = Depends(caller)) -> dict[str, Any]:
        bad = set(body.filters) - FILTER_KEYS
        if bad:
            raise HTTPException(status_code=400, detail=f"unsupported filter keys: {sorted(bad)}")
        t0 = time.perf_counter()
        ans = svc.ask(body.question, groups=list(ident.get("groups", [])), tenant=ident["tenant"],
                      filters=body.filters, k=body.k)
        return {"answer": ans.answer,
                "citations": [{"chunk_id": c.chunk_id, "source": Path(c.source).name} for c in ans.citations],
                "retrieved": [{"chunk_id": h.chunk.id, "department": h.chunk.metadata.get("department"),
                               "score": round(h.score, 4)} for h in ans.hits],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "flags": ans.flags}

    return app
