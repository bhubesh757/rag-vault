#!/usr/bin/env python3
"""Rerank hybrid-search candidates with a lexical, cross-encoder or LLM reranker and show rank changes.

Examples:
    python3 reranker.py --docs ../../../shared/sample_corpus "restocking fee" --reranker lexical
    python3 reranker.py --docs docs/ "battery warranty" --reranker cross-encoder --candidates 30 --top 5
    python3 reranker.py --docs docs/ "battery warranty" --reranker llm --mock

cross-encoder needs sentence-transformers (exit 3 when missing); llm uses the
provider from --llm (OPENAI_API_KEY etc. from the environment) or the mock.
"""
import _bootstrap  # noqa: F401

import argparse
import time

from ragkit.retrieval import get_reranker

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--reranker", choices=["lexical", "cross-encoder", "llm"], default="lexical")
    ap.add_argument("--model", help="cross-encoder model name")
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--llm", default="mock", help="LLM provider for --reranker llm: mock, openai, azure, anthropic")
    ap.add_argument("--mock", action="store_true", help="use the deterministic mock LLM")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.top < 1 or a.candidates < a.top:
        raise ValueError("need 1 <= --top <= --candidates")
    idx = _cli.quick_index([a.docs], strategy=a.strategy, size=a.size)
    cands = idx.hybrid(candidates=a.candidates).search(a.query, k=a.candidates)
    before = {h.chunk.id: i for i, h in enumerate(cands)}
    rr = get_reranker(a.reranker, llm=_cli.get_llm_for(a) if a.reranker == "llm" else None, model=a.model)
    t0 = time.perf_counter()
    top = rr.rerank(a.query, list(cands), top_k=a.top)
    ms = (time.perf_counter() - t0) * 1000
    rows = []
    for i, h in enumerate(top):
        r = _cli.hit_row(h)
        r.update({"new_rank": i, "old_rank": before.get(h.chunk.id)})
        rows.append(r)
    if a.json:
        _cli.dump({"query": a.query, "reranker": a.reranker, "candidates": len(cands), "latency_ms": round(ms, 2),
                   "results": rows})
        return 0
    print(f"{a.reranker} reranker: {len(cands)} candidates -> top {len(top)} in {ms:.1f} ms")
    for r in rows:
        move = "" if r["old_rank"] is None else f"(was #{r['old_rank'] + 1})"
        print(f"{r['new_rank'] + 1:>2}. {r['score']:8.4f}  {r['id']}  [{_cli.short_source(r['source'])}]  {move}")
        print("      " + " ".join(r["text"].split())[:120])
    return 0


if __name__ == "__main__":
    _cli.run(main)
