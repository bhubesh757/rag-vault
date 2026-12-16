#!/usr/bin/env python3
"""Trace each query through dense, BM25, fusion, reranking and context packing to find where the gold chunk was lost.

Examples:
    python3 retrieval_debugger.py --docs ../../../shared/sample_corpus --queries ../data/queries.jsonl
    python3 retrieval_debugger.py --docs docs/ --queries eval.jsonl --k 3 --max-tokens 800 --json

Queries file (JSONL): {"question": "...", "gold_chunk_sources": ["refund_policy.md"]}
and/or {"gold_chunk_ids": ["refund-policy-...#0"]}, optionally "answer_contains": "15%".
Verdicts: ok, missing_from_index, not_retrieved (no retriever finds it in the
candidate depth), lost_in_fusion, lost_in_rerank, lost_in_context (token budget).
Exit 1 with --fail-on-miss when any query is not ok.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.retrieval import LexicalReranker, build_context

import _cli


def first_rank(hits, is_gold):
    for i, h in enumerate(hits):
        if is_gold(h.chunk):
            return i + 1
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True, help="JSONL with question + gold_chunk_sources/gold_chunk_ids")
    ap.add_argument("--k", type=int, default=5, help="final top-k")
    ap.add_argument("--depth", type=int, default=50, help="candidate depth inspected per retriever")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--fail-on-miss", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = _cli.read_jsonl(a.queries)
    if not rows:
        raise ValueError(f"{a.queries}: no queries")
    idx = _cli.quick_index([a.docs], strategy=a.strategy, size=a.size)
    hyb = idx.hybrid(candidates=a.depth)
    rr = LexicalReranker()
    report = []
    for r in rows:
        q = r.get("question") or r.get("query")
        if not q:
            raise ValueError(f"query row without 'question': {r}")
        gold_ids = set(r.get("gold_chunk_ids") or [])
        gold_src = r.get("gold_chunk_sources") or r.get("gold_sources") or []
        needle = (r.get("answer_contains") or "").lower()

        def is_gold(c):
            if gold_ids and c.id in gold_ids:
                return True
            if gold_src and _cli.gold_match(c.metadata.get("source", ""), gold_src):
                return not needle or needle in c.text.lower()
            return bool(needle) and not gold_ids and not gold_src and needle in c.text.lower()

        in_index = any(is_gold(c) for c in idx.chunks)
        dense = idx.dense.search(q, k=a.depth)
        bm25 = idx.bm25.search(q, k=a.depth)
        fused = hyb.search(q, k=a.depth)
        reranked = rr.rerank(q, list(fused), top_k=a.k)
        ctx = build_context(reranked, max_tokens=a.max_tokens)
        ranks = {"dense": first_rank(dense, is_gold), "bm25": first_rank(bm25, is_gold),
                 "fused": first_rank(fused, is_gold), "reranked": first_rank(reranked, is_gold)}
        in_ctx = any(is_gold(h.chunk) for h in reranked if h.chunk.id in ctx.chunk_ids)
        if not in_index:
            verdict = "missing_from_index"
        elif ranks["dense"] is None and ranks["bm25"] is None:
            verdict = "not_retrieved"
        elif ranks["fused"] is None or ranks["fused"] > a.depth:
            verdict = "lost_in_fusion"
        elif ranks["reranked"] is None:
            verdict = "lost_in_rerank"
        elif not in_ctx:
            verdict = "lost_in_context"
        else:
            verdict = "ok"
        report.append({"question": q, "ranks": ranks, "in_context": in_ctx, "verdict": verdict,
                       "top": [h.chunk.id for h in reranked[:3]]})
    ok = sum(1 for x in report if x["verdict"] == "ok")
    summary = {"queries": len(report), "ok": ok, "hit_rate_at_k": round(ok / len(report), 4), "k": a.k,
               "verdicts": {v: sum(1 for x in report if x["verdict"] == v) for v in {x["verdict"] for x in report}}}
    if a.json:
        _cli.dump({"summary": summary, "queries": report})
    else:
        fmt = lambda v: "-" if v is None else str(v)  # noqa: E731
        print(f"{'verdict':<19} {'dense':>5} {'bm25':>5} {'fused':>5} {'rerank':>6}  question")
        for x in report:
            rk = x["ranks"]
            print(f"{x['verdict']:<19} {fmt(rk['dense']):>5} {fmt(rk['bm25']):>5} {fmt(rk['fused']):>5} "
                  f"{fmt(rk['reranked']):>6}  {x['question'][:70]}")
        print(f"\n{ok}/{len(report)} ok (gold chunk in final top-{a.k} context); verdicts: {summary['verdicts']}")
    return 1 if a.fail_on_miss and ok < len(report) else 0


if __name__ == "__main__":
    _cli.run(main)
