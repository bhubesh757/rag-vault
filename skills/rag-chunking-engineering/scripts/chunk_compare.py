#!/usr/bin/env python3
"""Compare chunking strategies on one document: size stats, overlap/coverage and retrieval recall@k.

Examples:
    python3 chunk_compare.py ../../../shared/sample_corpus/refund_policy.md \
        --strategies fixed,recursive,markdown --queries ../data/queries.jsonl --k 5
    python3 chunk_compare.py doc.md --strategies recursive,semantic,parent_child --queries q.jsonl --size 300 --json

Queries file (JSONL): {"question": "...", "answer_contains": "15% restocking fee"}.
A query counts as recalled when one of the top-k chunks contains the
answer_contains text (case-insensitive); rows with only "ground_truth" use 60%
word overlap instead. Retrieval is hybrid (mock dense + BM25, RRF).
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.chunking import STRATEGIES, chunk_stats, overlap_report
from ragkit.textutil import tokenize

import _cli


def recalled(text: str, row: dict) -> bool:
    needle = (row.get("answer_contains") or "").lower()
    if needle:
        return needle in text.lower()
    gt = set(tokenize(row.get("ground_truth") or row.get("answer") or ""))
    return bool(gt) and len(gt & set(tokenize(text))) / len(gt) >= 0.6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--strategies", default="fixed,recursive,markdown")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    names = [s.strip().replace("-", "_") for s in a.strategies.split(",") if s.strip()]
    bad = [s for s in names if s not in STRATEGIES]
    if bad or not names:
        raise ValueError(f"unknown strategies {bad}. Choose from: {', '.join(STRATEGIES)}")
    rows = _cli.read_jsonl(a.queries)
    if not rows:
        raise ValueError(f"{a.queries}: no queries")
    docs = _cli.load_docs([a.file])
    results = []
    for s in names:
        idx = _cli.QuickIndex(docs, strategy=s, size=a.size, overlap=a.overlap)
        hyb = idx.hybrid()
        hits_ok, rr = 0, 0.0
        per_query = []
        for r in rows:
            q = r.get("question") or r.get("query")
            hits = hyb.search(q, k=a.k)
            rank = next((i + 1 for i, h in enumerate(hits) if recalled(h.chunk.text, r)), None)
            hits_ok += rank is not None
            rr += 1 / rank if rank else 0.0
            per_query.append({"question": q, "rank": rank})
        all_chunks = idx.chunks + list(idx.parents.values())
        st = chunk_stats(all_chunks)
        ov = overlap_report(all_chunks, {d.id: len(d.text) for d in docs})
        results.append({"strategy": s, "chunks": st.get("chunks", 0), "mean_tokens": st.get("tokens", {}).get("mean"),
                        "max_tokens": st.get("tokens", {}).get("max"), "coverage": ov["coverage"],
                        "mean_overlap_chars": ov["mean_overlap_chars"], f"recall@{a.k}": round(hits_ok / len(rows), 4),
                        "mrr": round(rr / len(rows), 4), "queries": per_query})
    best = max(results, key=lambda x: (x[f"recall@{a.k}"], x["mrr"], -x["chunks"]))
    if a.json:
        _cli.dump({"file": a.file, "k": a.k, "size": a.size, "overlap": a.overlap, "results": results,
                   "best": best["strategy"]})
        return 0
    print(f"{'strategy':<15} {'chunks':>6} {'mean tok':>8} {'max tok':>7} {'coverage':>8} {'overlap':>7} "
          f"{'recall@' + str(a.k):>9} {'mrr':>6}")
    for x in results:
        print(f"{x['strategy']:<15} {x['chunks']:>6} {x['mean_tokens'] or 0:>8} {x['max_tokens'] or 0:>7} "
              f"{x['coverage']:>8.0%} {x['mean_overlap_chars']:>7} {x[f'recall@{a.k}']:>9.2f} {x['mrr']:>6.2f}")
    print(f"\nbest on these {len(rows)} queries: {best['strategy']} "
          "(small query sets are noisy; confirm on your own evaluation set)")
    return 0


if __name__ == "__main__":
    _cli.run(main)
