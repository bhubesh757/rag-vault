"""FastAPI service for a RAG pipeline: auth, tenant isolation, caching, SSE streaming, async ingest, metrics.

    from ragkit.serving.api import create_app
    app = create_app(RAGPipeline.mock(), api_keys={"key-a": {"tenant": "acme", "groups": ["all"]}})
    # uvicorn module:app  -- or set RAG_API_KEYS='{"key-a": {"tenant": "acme", "groups": ["hr"]}}'

Endpoints: ``GET /health``, ``GET /metrics`` (Prometheus text), ``POST /v1/query``,
``POST /v1/query/stream`` (server-sent events), ``POST /v1/ingest`` (202 + job id),
``GET /v1/jobs/{id}``. Every call except ``/health`` needs ``X-API-Key``. The key
decides the tenant and groups; the tenant is forced into every filter, so a client
filter can narrow results but never reach another tenant.
"""
# no ``from __future__ import annotations``: FastAPI resolves the handlers' annotations at runtime
import hmac
import json
import os
import threading
import time
from typing import Any, Iterator, Optional

from pydantic import BaseModel

from .. import __version__
from .._optional import require
from ..errors import ConfigError, RagkitError
from ..ingestion.loaders import make_doc_id
from ..log import get_logger
from ..models import Answer, Document, IngestRequest, QueryRequest
from ..security.acl import filter_for_user
from ..textutil import slug
from .cache import ResponseCache
from .monitor import Metrics
from .worker import IngestQueue

log = get_logger("serving.api")

MAX_INGEST_CHARS = int(os.environ.get("RAG_MAX_INGEST_CHARS", 5_000_000))


class Principal(BaseModel):
    """Who is calling: resolved from the API key, never from the request body."""

    key_id: str
    tenant: str
    groups: list[str] = []


def load_api_keys(api_keys: Optional[dict[str, Any]] = None) -> dict[str, Principal]:
    """Key -> principal map from ``api_keys`` or the ``RAG_API_KEYS`` JSON env var.

    Values are ``{"tenant": "...", "groups": [...]}`` or just the tenant name.
    """
    try:
        raw = api_keys if api_keys is not None else json.loads(os.environ.get("RAG_API_KEYS", "") or "{}")
    except ValueError as exc:
        raise ConfigError(f"RAG_API_KEYS is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("RAG_API_KEYS must be a JSON object of key -> {tenant, groups}")
    out: dict[str, Principal] = {}
    for i, (key, val) in enumerate(raw.items()):
        spec = {"tenant": val} if isinstance(val, str) else dict(val or {})
        if not key or not spec.get("tenant"):
            raise ConfigError(f"API key #{i + 1} needs a non-empty key and tenant")
        out[key] = Principal(key_id=f"key{i + 1}", tenant=str(spec["tenant"]), groups=list(spec.get("groups") or []))
    return out


class _RateLimiter:
    """Token bucket per API key (requests per minute)."""

    def __init__(self, per_minute: int) -> None:
        self.rate = per_minute / 60.0
        self.cap = float(per_minute)
        self.state: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, who: str) -> bool:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.state.get(who, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            ok = tokens >= 1.0
            self.state[who] = (tokens - 1.0 if ok else tokens, now)
            return ok


def _answer_json(a: Answer) -> dict[str, Any]:
    return {"answer": a.answer, "citations": [c.model_dump() for c in a.citations],
            "chunks": [{"id": h.chunk.id, "source": h.chunk.metadata.get("source", h.chunk.doc_id),
                        "score": round(h.score, 6)} for h in a.hits],
            "usage": a.usage, "latency_ms": a.latency_ms, "flags": a.flags}


def create_app(pipeline: Any = None, api_keys: Optional[dict[str, Any]] = None, *,
               cache: Optional[ResponseCache] = None, metrics: Optional[Metrics] = None,
               queue: Optional[IngestQueue] = None, cache_ttl: float = 300, metrics_public: bool = False,
               rate_limit_per_minute: Optional[int] = None) -> Any:
    """Build the FastAPI app (``pip install fastapi uvicorn``)."""
    fastapi = require("fastapi", "fastapi uvicorn", "the RAG API")
    from fastapi import Depends, HTTPException, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

    if pipeline is None:
        from ..pipeline import RAGPipeline
        cfg = os.environ.get("RAG_CONFIG")
        pipeline = RAGPipeline.from_config(cfg) if cfg else RAGPipeline.mock()
    keys = load_api_keys(api_keys)
    if not keys:
        log.warning("no API keys configured (RAG_API_KEYS): every protected endpoint will return 401")
    metrics = metrics or Metrics()
    cache = cache or ResponseCache(ttl=cache_ttl)
    generation = {"n": 0}  # bumped after each ingest so cached answers never outlive the index

    def _ingested(job: Any) -> None:
        if job.status == "done":
            generation["n"] += 1
            metrics.inc("ingest_jobs_total", status="done")
        else:
            metrics.inc("ingest_jobs_total", status="failed")

    queue = queue or IngestQueue(pipeline, on_done=_ingested)
    if queue.on_done is None:
        queue.on_done = _ingested
    limiter = _RateLimiter(rate_limit_per_minute) if rate_limit_per_minute else None

    app = fastapi.FastAPI(title="ragkit RAG API", version=__version__)
    app.state.pipeline, app.state.metrics, app.state.cache, app.state.queue = pipeline, metrics, cache, queue

    def principal(request: Request) -> Principal:
        supplied = request.headers.get("x-api-key") or ""
        found: Optional[Principal] = None
        for k, p in keys.items():  # compare against every key in constant time
            if hmac.compare_digest(supplied.encode(), k.encode()):
                found = p
        if not supplied or found is None:
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
        if limiter and not limiter.allow(found.key_id):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        return found

    @app.middleware("http")
    async def _measure(request: Request, call_next: Any) -> Any:
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            if path not in ("/metrics", "/health"):
                metrics.record_request(path, status, (time.perf_counter() - t0) * 1000)

    @app.exception_handler(RagkitError)
    async def _ragkit_error(_: Request, exc: RagkitError) -> Any:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    def _scoped_filter(req: QueryRequest, who: Principal) -> dict[str, Any]:
        return filter_for_user(who.groups, who.tenant, base=req.filter)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "cache": cache.backend, "queue": queue.backend}

    @app.get("/metrics")
    def prometheus(request: Request) -> Any:
        if not metrics_public:
            principal(request)
        st = cache.stats()
        metrics.set_gauge("cache_hit_rate", st["hit_rate"])
        return PlainTextResponse(metrics.prometheus_text(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/query")
    def query(req: QueryRequest, who: Principal = Depends(principal)) -> dict[str, Any]:
        flt = _scoped_filter(req, who)
        key = ResponseCache.make_key("q", who.tenant, sorted(who.groups), req.namespace, req.question, flt, req.k,
                                     generation["n"])
        hit = cache.get(key)
        if hit is not None:
            metrics.inc("cache_hits_total")
            return {**hit, "cached": True}
        metrics.inc("cache_misses_total")
        ans = pipeline.query(req.question, filter=flt, namespace=req.namespace, user_groups=who.groups,
                             tenant=who.tenant, k=req.k)
        body = _answer_json(ans)
        metrics.inc("tokens_total", ans.usage.get("input_tokens", 0) + ans.usage.get("output_tokens", 0))
        if "no_answer" in ans.flags:
            metrics.inc("no_answer_total")
        cache.set(key, body)
        return {**body, "cached": False}

    @app.post("/v1/query/stream")
    def query_stream(req: QueryRequest, who: Principal = Depends(principal)) -> Any:
        flt = _scoped_filter(req, who)

        def events() -> Iterator[str]:
            try:
                for item in pipeline.stream(req.question, filter=flt, namespace=req.namespace,
                                            user_groups=who.groups, tenant=who.tenant, k=req.k,
                                            include_answer=True):
                    if isinstance(item, str):
                        yield f"data: {json.dumps({'type': 'token', 'text': item})}\n\n"
                    else:
                        yield f"event: done\ndata: {json.dumps({'type': 'done', **_answer_json(item)})}\n\n"
            except Exception as exc:  # noqa: BLE001 - report inside the stream, headers are already sent
                log.warning("stream failed: %s", exc)
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'detail': 'generation failed'})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/ingest", status_code=202)
    def ingest(req: IngestRequest, who: Principal = Depends(principal)) -> dict[str, Any]:
        if sum(len(d.text) for d in req.documents) > MAX_INGEST_CHARS:
            raise HTTPException(status_code=413, detail=f"documents exceed {MAX_INGEST_CHARS} characters")
        prefix = slug(who.tenant, 40)
        docs = []
        for d in req.documents:
            md = {k: v for k, v in d.metadata.items() if k not in ("tenant", "doc_id", "source")}
            base_id = d.id or make_doc_id(d.source)
            docs.append(Document(id=f"{prefix}--{base_id}", text=d.text, source=d.source, metadata=md))
        job_id = queue.submit(docs, namespace=req.namespace, tenant=who.tenant)
        return {"job_id": job_id, "status": "queued", "documents": len(docs)}

    @app.get("/v1/jobs/{job_id}")
    def job(job_id: str, who: Principal = Depends(principal)) -> dict[str, Any]:
        j = queue.status(job_id)
        if j is None or j.tenant != who.tenant:  # other tenants' jobs do not exist for this caller
            raise HTTPException(status_code=404, detail="job not found")
        return j.model_dump()

    return app


def serve(pipeline: Any = None, host: str = "127.0.0.1", port: int = 8000, **kw: Any) -> None:
    """Run the API with uvicorn (``pip install uvicorn``)."""
    uvicorn = require("uvicorn", "uvicorn", "serving the RAG API")
    uvicorn.run(create_app(pipeline, **kw), host=host, port=port)
