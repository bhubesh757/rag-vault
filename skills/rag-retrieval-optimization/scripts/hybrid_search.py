#!/usr/bin/env python3
"""Hybrid search: fuse dense and BM25 results with reciprocal rank fusion or weighted scores.

Examples:
    python3 hybrid_search.py --docs ../../../shared/sample_corpus "restocking fee for opened hardware"
    python3 hybrid_search.py --docs docs/ "Orion AMR price" --fusion weighted --weights 0.3,0.7
    python3 hybrid_search.py --docs docs/ "refund" --filter format=markdown --json

The same metadata filter is applied to both retrievers before fusion. --explain
shows each retriever's own top results next to the fused list.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.embeddings import get_embedder

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    ap.add_argument("--weights", default="0.5,0.5", help="dense,bm25 weights (default 0.5,0.5)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=20, help="results taken from each retriever before fusion")
    ap.add_argument("--filter", action="append", metavar="KEY=VALUE")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--explain", action="store_true", help="also show dense and BM25 lists")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    try:
        weights = tuple(float(x) for x in a.weights.split(","))
    except ValueError as exc:
        raise ValueError(f"--weights must be two numbers like 0.5,0.5: {exc}") from exc
    if len(weights) != 2 or any(w < 0 for w in weights):
        raise ValueError("--weights needs two non-negative numbers: dense,bm25")
    idx = _cli.quick_index([a.docs], strategy=a.strategy, size=a.size, overlap=a.overlap,
                           embedder=get_embedder(a.provider))
    flt = _cli.parse_filter(a.filter)
    hyb = idx.hybrid(a.fusion, weights, a.candidates)
    hits = hyb.search(a.query, k=a.k, filter=flt)
    dense = idx.dense.search(a.query, k=a.k, filter=flt) if a.explain or a.json else []
    sparse = idx.bm25.search(a.query, k=a.k, filter=flt) if a.explain or a.json else []
    if a.json:
        _cli.dump({"query": a.query, "fusion": a.fusion, "weights": weights, "filter": flt,
                   "hits": [_cli.hit_row(h) for h in hits],
                   "dense": [h.chunk.id for h in dense], "bm25": [h.chunk.id for h in sparse]})
        return 0
    print(f"hybrid ({a.fusion}) over {len(idx.chunks)} chunks, filter={flt or '-'}")
    _cli.print_hits(hits)
    if a.explain:
        print("\ndense only:  " + ", ".join(h.chunk.id for h in dense))
        print("bm25 only:   " + ", ".join(h.chunk.id for h in sparse))
    return 0


if __name__ == "__main__":
    _cli.run(main)
