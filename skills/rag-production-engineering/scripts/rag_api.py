#!/usr/bin/env python3
"""Serve a RAG pipeline as an authenticated FastAPI service, or smoke-test that service in-process.

Examples:
    python3 rag_api.py smoke                                   # in-process checks, mock models, no network
    python3 rag_api.py smoke --json
    python3 rag_api.py serve --docs ../../../shared/sample_corpus --mock --port 8000
    RAG_API_KEYS='{"<key>": {"tenant": "acme", "groups": ["all"]}}' \
        python3 rag_api.py serve --config ../data/config.json --docs /data/docs --tenant acme

Endpoints (ragkit.serving.api): GET /health, GET /metrics, POST /v1/query,
POST /v1/query/stream (SSE), POST /v1/ingest (202 + job id), GET /v1/jobs/{id}.
Every endpoint except /health needs X-API-Key; the key decides tenant and groups.
Keys come from RAG_API_KEYS (JSON) and never from files. `serve --mock` without
RAG_API_KEYS makes one random development key and prints it to stderr.

Exit codes: 0 ok, 1 a smoke check failed, 2 bad input, 3 fastapi/uvicorn missing.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

import _cli
from ragkit._optional import require

CORPUS = Path(__file__).resolve().parents[3] / "shared" / "sample_corpus"
# used by `smoke` when the repo's sample corpus is not next to the script (an installed skill)
FALLBACK_DOCS = [
    ("refund_policy.md", "# Refund policy\n\nCustomers can return unopened hardware within 30 days of delivery "
                         "for a full refund. Opened items carry a 15% restocking fee."),
    ("warranty.md", "# Warranty\n\nAll robots include a 24-month limited warranty from the date of delivery."),
]


def _pipeline(a: argparse.Namespace):
    rag = _cli.build_pipeline(a.config, a.mock)
    docs = a.docs or (str(CORPUS) if a.mock and CORPUS.exists() else None)
    if docs:
        if not Path(docs).exists():
            raise FileNotFoundError(f"--docs {docs} does not exist")
        rep = rag.ingest(docs, tenant=a.tenant)
        print(f"ingested {rep.documents} documents / {rep.chunks} chunks"
              f"{' for tenant ' + a.tenant if a.tenant else ''}", file=sys.stderr)
    return rag


def cmd_serve(a: argparse.Namespace) -> int:
    require("fastapi", "fastapi uvicorn", "the RAG API")
    uvicorn = require("uvicorn", "uvicorn", "serving the RAG API")
    from ragkit.serving import create_app

    a.tenant = a.tenant or os.environ.get("RAG_TENANT") or "default"
    rag = _pipeline(a)
    keys = None
    if not os.environ.get("RAG_API_KEYS"):
        if not a.mock:
            print("warning: RAG_API_KEYS is not set; every protected endpoint will answer 401", file=sys.stderr)
        else:
            dev = secrets.token_urlsafe(24)
            keys = {dev: {"tenant": a.tenant, "groups": ["all"]}}
            print(f"development key (this process only): X-API-Key: {dev}", file=sys.stderr)
    app = create_app(rag, api_keys=keys, metrics_public=a.metrics_public,
                     rate_limit_per_minute=a.rate_limit or None)
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)
    return 0


def cmd_smoke(a: argparse.Namespace) -> int:
    require("fastapi", "fastapi httpx", "the RAG API smoke test")
    require("httpx", "httpx", "fastapi.testclient")
    from fastapi.testclient import TestClient

    from ragkit.serving import IngestQueue, ResponseCache, create_app

    a.mock = True  # smoke never touches a real provider
    a.tenant = a.tenant or "acme"
    if a.docs or CORPUS.exists():
        rag = _pipeline(a)
    else:
        from ragkit.models import Document
        rag = _cli.build_pipeline(a.config, True)
        rag.ingest([Document(id=n.split(".")[0], text=t, source=n) for n, t in FALLBACK_DOCS], tenant=a.tenant)
    acme, globex = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
    keys = {acme: {"tenant": a.tenant, "groups": ["all"]}, globex: {"tenant": "globex", "groups": ["all"]}}
    app = create_app(rag, api_keys=keys, cache=ResponseCache(redis_url=""),
                     queue=IngestQueue(rag, redis_url=""))
    c = TestClient(app)
    H = {"X-API-Key": acme}
    q = {"question": a.question}
    results: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})

    r = c.get("/health")
    check("health is public and ok", r.status_code == 200 and r.json().get("status") == "ok", str(r.status_code))
    r = c.post("/v1/query", json=q)
    check("query without key is 401", r.status_code == 401, str(r.status_code))
    r = c.post("/v1/query", json=q, headers={"X-API-Key": "not-a-key"})
    check("query with wrong key is 401", r.status_code == 401, str(r.status_code))
    r = c.post("/v1/query", json=q, headers=H)
    body = r.json() if r.status_code == 200 else {}
    check("query answers with citations", r.status_code == 200 and a.expect.lower() in body.get("answer", "").lower()
          and bool(body.get("citations")), body.get("answer", str(r.status_code))[:120])
    r2 = c.post("/v1/query", json=q, headers=H)
    check("repeat query is served from cache", r2.status_code == 200 and r2.json().get("cached") is True)
    r = c.post("/v1/query", json=q, headers={"X-API-Key": globex})
    other = r.json() if r.status_code == 200 else {}
    check("other tenant cannot see acme documents", r.status_code == 200 and not other.get("citations")
          and a.expect.lower() not in other.get("answer", "").lower(), other.get("answer", "")[:80])
    r = c.post("/v1/query", json={**q, "filter": {"tenant": "acme"}}, headers={"X-API-Key": globex})
    other = r.json() if r.status_code == 200 else {}
    check("tenant in client filter is overridden", r.status_code == 200 and not other.get("citations"))
    r = c.post("/v1/query", json={**q, "unknown": 1}, headers=H)
    check("unknown body fields are rejected (422)", r.status_code == 422, str(r.status_code))
    with c.stream("POST", "/v1/query/stream", json=q, headers=H) as s:
        text = "".join(s.iter_text())
    check("SSE stream ends with a done event", s.status_code == 200 and "event: done" in text)
    doc = {"id": "smoke-doc", "source": "smoke.md", "text": "The smoke test passphrase is 'blue heron'."}
    r = c.post("/v1/ingest", json={"documents": [doc]}, headers={"X-API-Key": globex})
    job_id = r.json().get("job_id") if r.status_code == 202 else None
    job = app.state.queue.wait(job_id, timeout=30) if job_id else None
    check("async ingest job completes", job is not None and job.status == "done",
          job.status if job else str(r.status_code))
    r = c.get(f"/v1/jobs/{job_id}", headers=H)
    check("jobs of another tenant are 404", r.status_code == 404, str(r.status_code))
    r = c.post("/v1/query", json={"question": "What is the smoke test passphrase?"}, headers={"X-API-Key": globex})
    check("ingested document is queryable by its tenant", "blue heron" in r.json().get("answer", ""))
    r = c.post("/v1/query", json={"question": "What is the smoke test passphrase?"}, headers=H)
    check("ingested document is invisible to other tenants", "blue heron" not in r.json().get("answer", ""))
    r = c.get("/metrics")
    check("metrics require a key", r.status_code == 401, str(r.status_code))
    r = c.get("/metrics", headers=H)
    check("metrics expose latency quantiles", r.status_code == 200 and 'quantile="0.95"' in r.text)

    snap = app.state.metrics.snapshot()
    failed = [x for x in results if not x["ok"]]
    if a.json:
        _cli.dump({"passed": not failed, "checks": results, "metrics": snap})
    else:
        for x in results:
            print(f"[{'PASS' if x['ok'] else 'FAIL'}] {x['check']}" + (f"  ({x['detail']})" if x["detail"] and
                                                                         not x["ok"] else ""))
        print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; "
              f"requests={snap['requests']:.0f} p95={snap['p95_ms']:.1f} ms cache_hit_rate={snap['cache_hit_rate']:.2f}")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--docs", help="file or folder to ingest at start-up (with --mock: the sample corpus)")
    common.add_argument("--config", help="RAGConfig JSON/YAML (default: built-in defaults)")
    common.add_argument("--mock", action="store_true", help="mock embedder + LLM, no network")
    common.add_argument("--tenant", help="tenant to ingest --docs under (serve: $RAG_TENANT or 'default'; "
                        "only API keys of that tenant can see them)")
    s = sub.add_parser("serve", parents=[common], help="run the API with uvicorn")
    s.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    s.add_argument("--metrics-public", action="store_true", help="serve /metrics without a key (scrape inside a VPC)")
    s.add_argument("--rate-limit", type=int, default=0, help="requests per minute per key (0 = off)")
    s.add_argument("--log-level", default="info")
    m = sub.add_parser("smoke", parents=[common], help="in-process checks with TestClient")
    m.add_argument("--question", default="How many days do customers have to request a refund?")
    m.add_argument("--expect", default="30 days", help="text the answer must contain")
    m.add_argument("--json", action="store_true")
    a = ap.parse_args()
    return cmd_serve(a) if a.cmd == "serve" else cmd_smoke(a)


if __name__ == "__main__":
    sys.exit(_cli.run(main))
