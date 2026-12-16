#!/usr/bin/env python3
"""Benchmark embedding providers on your own queries: recall@k, MRR, nDCG@k, throughput and dimension.

Examples:
    python3 embedding_benchmark.py --providers mock --queries ../data/queries.jsonl --docs ../../../shared/sample_corpus
    python3 embedding_benchmark.py --providers mock,sentence-transformers --queries q.jsonl --docs docs/ --k 5 --json
    python3 embedding_benchmark.py --providers openai:text-embedding-3-small,openai:text-embedding-3-large ...

Each provider may carry a model after a colon. Queries file (JSONL):
{"question": "...", "gold_chunk_sources": ["refund_policy.md"]}. A provider
whose package or key is missing is reported as skipped; exit 3 when every
provider was skipped. The mock embedder is lexical, so it is a floor, not a
quality reference.
"""
import _bootstrap  # noqa: F401

import argparse
import math
import time

from ragkit.chunking import chunk_documents
from ragkit.embeddings import get_embedder
from ragkit.errors import ConfigError, MissingDependency, ProviderError
from ragkit.vectorstores import InMemoryStore

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--providers", default="mock")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = _cli.read_jsonl(a.queries)
    if not rows:
        raise ValueError(f"{a.queries}: no queries")
    docs = _cli.load_docs([a.docs])
    chunks = [c for c in chunk_documents(docs, a.strategy, size=a.size, overlap=50) if not c.metadata.get("is_parent")]
    results = []
    for spec in [p.strip() for p in a.providers.split(",") if p.strip()]:
        name, _, model = spec.partition(":")
        try:
            emb = get_embedder(name, model=model or None)
            t0 = time.perf_counter()
            vecs = emb.embed([c.text for c in chunks])
            embed_s = time.perf_counter() - t0
        except (MissingDependency, ConfigError, ProviderError) as exc:
            results.append({"provider": spec, "skipped": str(exc)})
            continue
        store = InMemoryStore()
        store.upsert(chunks, vecs)
        hit, rr, ndcg, qlat = 0, 0.0, 0.0, []
        for r in rows:
            gold = r.get("gold_chunk_sources") or []
            t = time.perf_counter()
            hits = store.search(emb.embed_query(r["question"]), k=a.k)
            qlat.append((time.perf_counter() - t) * 1000)
            rels = [1 if _cli.gold_match(h.chunk.metadata.get("source", ""), gold) else 0 for h in hits]
            if any(rels):
                hit += 1
                rr += 1 / (rels.index(1) + 1)
            dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
            ideal_n = min(a.k, sum(1 for c in chunks if _cli.gold_match(c.metadata.get("source", ""), gold)))
            idcg = sum(1 / math.log2(i + 2) for i in range(ideal_n))
            ndcg += dcg / idcg if idcg else 0.0
        n = len(rows)
        results.append({"provider": spec, "model": emb.name, "dim": emb.dim, f"recall@{a.k}": round(hit / n, 4),
                        "mrr": round(rr / n, 4), f"ndcg@{a.k}": round(ndcg / n, 4),
                        "chunks_per_s": round(len(chunks) / embed_s, 1) if embed_s else None,
                        "query_ms_avg": round(sum(qlat) / n, 3),
                        "index_mb": round(len(chunks) * emb.dim * 4 / 1e6, 3)})
    if a.json:
        _cli.dump({"queries": len(rows), "chunks": len(chunks), "k": a.k, "results": results})
    else:
        print(f"{len(rows)} queries over {len(chunks)} chunks, k={a.k}")
        print(f"{'provider':<34} {'dim':>5} {'recall':>7} {'mrr':>6} {'ndcg':>6} {'chunks/s':>9}")
        for r in results:
            if "skipped" in r:
                print(f"{r['provider']:<34} skipped: {r['skipped']}")
            else:
                print(f"{r['provider']:<34} {r['dim']:>5} {r[f'recall@{a.k}']:>7.2f} {r['mrr']:>6.2f} "
                      f"{r[f'ndcg@{a.k}']:>6.2f} {r['chunks_per_s'] or 0:>9}")
    ran = [r for r in results if "skipped" not in r]
    if not ran:
        return 3
    return 0


if __name__ == "__main__":
    _cli.run(main)
