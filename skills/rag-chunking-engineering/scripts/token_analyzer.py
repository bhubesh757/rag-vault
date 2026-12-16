#!/usr/bin/env python3
"""Count tokens per document and estimate embedding cost for a corpus.

Examples:
    python3 token_analyzer.py ../../../shared/sample_corpus
    python3 token_analyzer.py docs/ --model cl100k_base --price-per-1k 0.00002 --json
    python3 token_analyzer.py a.md b.pdf --chunk-size 400

Uses tiktoken when installed and its encoding can load, otherwise a calibrated
regex estimate (the output says which). --price-per-1k is the embedding price
per 1,000 tokens in USD; check your provider's current price list.
"""
import _bootstrap  # noqa: F401

import argparse
import math

from ragkit.textutil import percentile
from ragkit.tokens import backend, count_tokens

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--model", default="cl100k_base", help="tiktoken encoding or model name")
    ap.add_argument("--price-per-1k", type=float, default=0.00002, help="USD per 1k tokens (default 0.00002)")
    ap.add_argument("--chunk-size", type=int, default=500, help="tokens per chunk for the chunk-count estimate")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.price_per_1k < 0 or a.chunk_size < 1:
        raise ValueError("--price-per-1k must be >= 0 and --chunk-size >= 1")
    docs = _cli.load_docs(a.paths)
    rows = []
    for d in docs:
        t = count_tokens(d.text, a.model)
        rows.append({"source": d.source, "format": d.metadata.get("format"), "chars": len(d.text), "tokens": t,
                     "chars_per_token": round(len(d.text) / t, 2) if t else 0.0,
                     "est_chunks": max(1, math.ceil(t / a.chunk_size)) if t else 0})
    toks = [r["tokens"] for r in rows]
    total = sum(toks)
    summary = {"documents": len(rows), "total_tokens": total, "total_chars": sum(r["chars"] for r in rows),
               "p50_tokens": percentile(toks, 50), "p95_tokens": percentile(toks, 95), "max_tokens": max(toks),
               "est_chunks": sum(r["est_chunks"] for r in rows), "tokenizer": backend(a.model),
               "price_per_1k": a.price_per_1k, "embedding_cost_usd": round(total / 1000 * a.price_per_1k, 6)}
    if a.json:
        _cli.dump({"summary": summary, "documents": rows})
        return 0
    w = max(len(_cli.short_source(r["source"])) for r in rows)
    print(f"{'document':<{w}}  {'tokens':>7}  {'chars':>7}  {'c/t':>5}")
    for r in sorted(rows, key=lambda r: -r["tokens"]):
        print(f"{_cli.short_source(r['source']):<{w}}  {r['tokens']:>7}  {r['chars']:>7}  {r['chars_per_token']:>5}")
    print(f"\n{summary['documents']} documents, {total} tokens ({summary['tokenizer']}), "
          f"p50 {summary['p50_tokens']:.0f}, p95 {summary['p95_tokens']:.0f}; "
          f"~{summary['est_chunks']} chunks at {a.chunk_size} tokens")
    print(f"embedding cost at ${a.price_per_1k}/1k tokens: ${summary['embedding_cost_usd']:.6f} "
          f"(re-embedding the corpus costs the same again)")
    return 0


if __name__ == "__main__":
    _cli.run(main)
