#!/usr/bin/env python3
"""Build the LLM context for a query: retrieve, optionally compress, dedupe and pack within a token budget.

Examples:
    python3 context_builder.py --docs ../../../shared/sample_corpus "restocking fee" --max-tokens 1500
    python3 context_builder.py --docs docs/ "battery warranty" --max-tokens 400 --compress --order source
    python3 context_builder.py --docs docs/ "refund window" --json

Each block starts with a [chunk_id] header, the citation format the answer
prompt asks the model to use.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.retrieval import build_context, compress

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--k", type=int, default=8, help="hits retrieved before packing")
    ap.add_argument("--compress", action="store_true", help="keep only query-relevant sentences")
    ap.add_argument("--order", choices=["relevance", "source"], default="relevance")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    idx = _cli.quick_index([a.docs], strategy=a.strategy, size=a.size)
    hits = idx.hybrid().search(a.query, k=a.k)
    if a.compress:
        hits = compress(hits, a.query)
    bundle = build_context(hits, max_tokens=a.max_tokens, dedupe=not a.no_dedupe, order=a.order)
    if a.json:
        _cli.dump({"query": a.query, **bundle.model_dump()})
        return 0
    print(bundle.text)
    print(f"\n--- {bundle.tokens} tokens, {len(bundle.chunk_ids)} chunks used, "
          f"{len(bundle.dropped)} dropped ({', '.join(bundle.dropped) or '-'})")
    return 0


if __name__ == "__main__":
    _cli.run(main)
