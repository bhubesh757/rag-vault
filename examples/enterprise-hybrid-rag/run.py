#!/usr/bin/env python3
"""Enterprise hybrid RAG demo: ingest four sources with ACLs, then exercise the FastAPI app in-process.

    python3 examples/enterprise-hybrid-rag/run.py --mock            # offline checks, exit 1 on any failure
    python3 examples/enterprise-hybrid-rag/run.py --mock --serve    # uvicorn on 127.0.0.1:8000 (needs RAG_API_KEYS)
    RAG_API_KEYS='{"<key>": {"tenant": "northwind", "groups": ["hr"]}}' python3 run.py --serve

--mock uses mock embeddings/LLM. The demo generates random API keys at run
time; nothing secret is stored. Without fastapi it calls the service directly.
"""
import argparse
import os
import secrets
import sys
from pathlib import Path

if "--mock" in sys.argv[1:]:  # mock mode never touches the network (no tiktoken download)
    os.environ.setdefault("RAGKIT_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from enterprise_rag import build_service, create_app  # noqa: E402

CHECKS = [
    # (who, question, filters, must_contain, chunk-id prefix that must NOT be retrieved)
    ("hr", "What is the annual bonus target?", {}, "10%", None),
    ("engineering", "What is the annual bonus target?", {}, "know based on", "compensation"),
    ("engineering", "What does error E-221 mean?", {}, "battery temperature", None),
    ("sales", "What is the list price of the Orion AMR?", {"department": "sales"}, "42000", None),
    ("support", "How many vacation days do full-time employees get?", {}, "25 vacation days", None),
    ("support", "How do I reset an Orion AMR?", {"department": "support"}, "10 seconds", None),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--serve", action="store_true", help="run the API with uvicorn")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    try:
        svc = build_service(mock=a.mock)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}\nhint: use --mock for offline mock models", file=sys.stderr)
        return 2
    print(f"ingested {svc.rag.store.count()} chunks from {len(svc.sources)} source entries (tenant {svc.tenant})")
    if a.serve:
        import uvicorn
        uvicorn.run(create_app(svc), host=a.host, port=a.port)
        return 0
    demo_keys = {who: secrets.token_urlsafe(16) for who in ("hr", "engineering", "sales", "support")}
    keys = {k: {"tenant": "northwind", "groups": [who]} for who, k in demo_keys.items()}
    failures = []
    try:
        from fastapi.testclient import TestClient
        client = TestClient(create_app(svc, api_keys=keys))
    except ImportError:
        client = None
        print("fastapi not installed: calling the service directly (pip install fastapi httpx for the API checks)")
    if client is not None:
        if client.get("/health").status_code != 200:
            failures.append("health")
        if client.post("/v1/query", json={"question": "hi"}).status_code != 401:
            failures.append("missing key should be 401")
        if client.post("/v1/query", json={"question": "hi"}, headers={"X-API-Key": "wrong"}).status_code != 401:
            failures.append("wrong key should be 401")
        r = client.post("/v1/query", json={"question": "x", "filters": {"tenant": "other"}},
                        headers={"X-API-Key": demo_keys["hr"]})
        if r.status_code != 400:
            failures.append("tenant filter override should be rejected (400)")
    for who, q, flt, must, forbidden in CHECKS:
        if client is not None:
            r = client.post("/v1/query", json={"question": q, "filters": flt}, headers={"X-API-Key": demo_keys[who]})
            body = r.json()
        else:
            ans = svc.ask(q, groups=[who], tenant="northwind", filters=flt)
            body = {"answer": ans.answer, "retrieved": [{"chunk_id": h.chunk.id} for h in ans.hits]}
        ok = must.lower() in body["answer"].lower()
        if forbidden and any(x["chunk_id"].startswith(forbidden) for x in body.get("retrieved", [])):
            ok = False
        print(f"[{'ok ' if ok else 'BAD'}] {who:<11} {q}{'  filters=' + str(flt) if flt else ''}\n      -> {body['answer']}")
        if not ok:
            failures.append(f"{who}: {q}")
    print(f"\n{len(CHECKS)} access-controlled queries; " + ("all checks passed" if not failures else
                                                           f"FAILED: {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
