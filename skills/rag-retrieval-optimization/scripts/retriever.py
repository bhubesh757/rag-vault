#!/usr/bin/env python3
"""Search a folder of documents with dense (embedding) or BM25 (keyword) retrieval.

Examples:
    python3 retriever.py --docs ../../../shared/sample_corpus "What is the refund window?" --mode dense
    python3 retriever.py --docs docs/ "restocking fee" --mode bm25 --k 3 --json
    python3 retriever.py --docs docs/ "password rules" --filter format=html

The documents are chunked and embedded on the fly with the deterministic mock
embedder (use --provider to pick a real one). Exit 2 on bad input.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.embeddings import get_embedder

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--docs", required=True, help="file or folder to search")
    ap.add_argument("--mode", choices=["dense", "bm25"], default="dense")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--filter", action="append", metavar="KEY=VALUE", help="metadata filter (repeatable)")
    ap.add_argument("--strategy", default="recursive", help="chunking strategy (default recursive)")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--provider", default="mock", help="embedding provider for dense mode (default mock)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.k < 1:
        raise ValueError("--k must be >= 1")
    idx = _cli.quick_index([a.docs], strategy=a.strategy, size=a.size, overlap=a.overlap,
                           embedder=get_embedder(a.provider))
    flt = _cli.parse_filter(a.filter)
    retr = idx.dense if a.mode == "dense" else idx.bm25
    hits = retr.search(a.query, k=a.k, filter=flt)
    if a.json:
        _cli.dump({"query": a.query, "mode": a.mode, "filter": flt, "hits": [_cli.hit_row(h) for h in hits]})
    else:
        print(f"{a.mode} retrieval over {len(idx.chunks)} chunks from {len(idx.docs)} documents")
        _cli.print_hits(hits)
    return 0


if __name__ == "__main__":
    _cli.run(main)
