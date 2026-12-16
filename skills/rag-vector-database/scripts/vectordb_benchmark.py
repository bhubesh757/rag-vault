#!/usr/bin/env python3
"""Benchmark vector store backends on synthetic vectors: insert rate, search p50/p95 latency, recall@k and filtered recall.

Examples:
    python3 vectordb_benchmark.py --backends memory --n 2000 --dim 128 --k 10
    python3 vectordb_benchmark.py --backends memory,faiss,chroma,qdrant --n 20000 --dim 384 --json
    python3 vectordb_benchmark.py --backends faiss --faiss-index hnsw --n 50000 --dim 128

Recall is measured against exact brute-force search over the same vectors.
"filtered recall" searches with tenant=a (half the vectors) and drops to 0
when any other tenant leaks in. Backends whose package is missing are listed
as skipped (exit 3 when none ran). Local backends use a temporary folder.
"""
import _bootstrap  # noqa: F401

import argparse
import shutil
import tempfile
from pathlib import Path

from ragkit.errors import MissingDependency
from ragkit.vectorstores import BACKENDS, get_store
from ragkit.vectorstores.ops import benchmark

import _cli

LOCAL = {"memory", "faiss", "chroma", "qdrant"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", default="memory")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--faiss-index", choices=["flat", "hnsw"], default="flat")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    names = [b.strip() for b in a.backends.split(",") if b.strip()]
    bad = [b for b in names if b not in BACKENDS]
    if bad:
        raise ValueError(f"unknown backends {bad}; choose from {', '.join(BACKENDS)}")
    if a.n < a.k or a.dim < 2 or a.k < 1:
        raise ValueError("need --n >= --k >= 1 and --dim >= 2")
    tmp = Path(tempfile.mkdtemp(prefix="vdb-bench-"))
    results = []
    try:
        for name in names:
            try:
                kw = {"path": str(tmp / name)} if name in LOCAL and name != "memory" else {}
                if name == "faiss":
                    kw["index"] = a.faiss_index
                store = get_store(name, collection=f"bench_{name}", **kw)
                res = benchmark(store, n=a.n, dim=a.dim, k=a.k, queries=a.queries)
                if hasattr(store, "close"):
                    store.close()
                results.append(res)
            except MissingDependency as exc:
                results.append({"backend": name, "skipped": str(exc)})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        _cli.dump({"n": a.n, "dim": a.dim, "k": a.k, "results": results})
    else:
        print(f"n={a.n} dim={a.dim} k={a.k} queries={a.queries}")
        print(f"{'backend':<10} {'insert/s':>10} {'p50 ms':>8} {'p95 ms':>8} {'recall@k':>9} {'filtered recall':>16}")
        for r in results:
            if "skipped" in r:
                print(f"{r['backend']:<10} skipped: {r['skipped']}")
                continue
            print(f"{r['backend']:<10} {r['insert_per_s'] or 0:>10} {r['search_p50_ms']:>8} {r['search_p95_ms']:>8} "
                  f"{r['recall_at_k']:>9} {r['filtered_recall_at_k'] if r['filtered_recall_at_k'] is not None else '-':>16}")
    return 0 if any("skipped" not in r for r in results) else 3


if __name__ == "__main__":
    _cli.run(main)
