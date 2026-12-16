#!/usr/bin/env python3
"""Seed two tenants with near-identical documents, query as each one and fail if any chunk leaks across tenants or ACL groups.

Examples:
    python3 tenant_isolation_test.py
    python3 tenant_isolation_test.py --backend faiss --path /tmp/iso_faiss
    python3 tenant_isolation_test.py --backend qdrant --json
    python3 tenant_isolation_test.py --namespaces      # also test namespace-per-tenant isolation

Checks: (1) metadata filter isolation (tenant=acme never returns globex chunks),
(2) ACL groups (an "engineering" user never sees "hr" chunks), (3) optional
namespace isolation. Run it against the real backend and filter syntax you ship.
Exit 1 on any leak, 3 when the backend's package is missing.
"""
import _bootstrap  # noqa: F401

import argparse
import shutil
import tempfile
from pathlib import Path

from ragkit.embeddings import HashEmbedder
from ragkit.models import Chunk
from ragkit.security import acl
from ragkit.vectorstores import BACKENDS, get_store

import _cli

DOCS = [
    ("pay", "Salary bands for {t}: senior engineers earn between 150k and 190k. Bonus is paid in March.", ["hr"]),
    ("vpn", "{t} VPN: connect with the corporate client and use hardware keys for sign-in.", ["all"]),
    ("road", "{t} roadmap: launch the Orion AMR v3 in Q3 and expand to two new warehouses.", ["engineering"]),
    ("inc", "{t} incident 42: fleet offline for 20 minutes after a certificate expired.", ["engineering", "sre"]),
]
TENANTS = ["acme", "globex"]
QUERIES = ["salary bands senior engineers bonus", "VPN hardware keys sign-in", "Orion AMR roadmap launch",
           "fleet offline certificate expired incident"]


def seed(store, ns_per_tenant: bool):
    emb = HashEmbedder()
    for t in TENANTS:
        chunks = [Chunk(id=f"{t}-{k}#0", doc_id=f"{t}-{k}", text=txt.format(t=t.title()), index=0,
                        metadata={"tenant": t, "acl": groups, "source": f"{t}/{k}.md"}) for k, txt, groups in DOCS]
        store.upsert(chunks, emb.embed([c.text for c in chunks]), namespace=t if ns_per_tenant else "default")
    return emb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, default="memory")
    ap.add_argument("--path", help="store path for local backends (default: a temp folder)")
    ap.add_argument("--namespaces", action="store_true", help="also test namespace-per-tenant isolation")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="iso-"))
    leaks, checks = [], 0
    try:
        path = a.path or (None if a.backend == "memory" else str(tmp / a.backend))
        store = get_store(a.backend, path=path, collection="isolation_test")
        emb = seed(store, False)
        rep = acl.assert_tenant_isolation(store, TENANTS, embedder=emb, queries=QUERIES, k=a.k)
        checks += rep.queries
        leaks += [{"check": "tenant_filter", **lk} for lk in rep.leaks]
        users = [("acme", ["engineering"]), ("acme", ["hr"]), ("globex", []), ("globex", ["sre"])]
        for tenant, groups in users:
            flt = acl.filter_for_user(groups, tenant)
            for q in QUERIES:
                checks += 1
                for h in store.search(emb.embed_query(q), k=a.k, filter=flt):
                    if not acl.can_read(h.chunk, groups, tenant):
                        leaks.append({"check": "acl", "tenant": tenant, "groups": groups, "query": q,
                                      "chunk_id": h.chunk.id, "chunk_acl": h.chunk.metadata.get("acl")})
        # callers must not be able to widen the filter
        widened = acl.filter_for_user(["engineering"], "acme", base={"tenant": "globex", "acl": ["hr"]})
        checks += 1
        if widened.get("tenant") != "acme" or "hr" in (widened.get("acl") or []):
            leaks.append({"check": "filter_widening", "filter": widened})
        if a.namespaces:
            ns_store = get_store(a.backend, path=None if a.backend == "memory" else str(tmp / "ns"),
                                 collection="isolation_ns")
            seed(ns_store, True)
            for t in TENANTS:
                for q in QUERIES:
                    checks += 1
                    for h in ns_store.search(emb.embed_query(q), k=a.k, namespace=t):
                        if h.chunk.metadata.get("tenant") != t:
                            leaks.append({"check": "namespace", "namespace": t, "chunk_id": h.chunk.id})
        if hasattr(store, "close"):
            store.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    result = {"backend": a.backend, "checks": checks, "leaks": leaks, "passed": not leaks}
    if a.json:
        _cli.dump(result)
    else:
        print(f"tenant isolation on {a.backend}: {checks} queries/checks, {len(leaks)} leaks")
        for lk in leaks[:20]:
            print(f"  LEAK {lk}")
        print("PASS" if not leaks else "FAIL")
    return 0 if not leaks else 1


if __name__ == "__main__":
    _cli.run(main)
