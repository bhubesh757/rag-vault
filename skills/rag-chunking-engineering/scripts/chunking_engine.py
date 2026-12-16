#!/usr/bin/env python3
"""Split a document into chunks with any ragkit strategy and print the chunks with size statistics.

Examples:
    python3 chunking_engine.py --list
    python3 chunking_engine.py ../../../shared/sample_corpus/refund_policy.md --strategy recursive
    python3 chunking_engine.py doc.md --strategy markdown --size 800 --overlap 0 --json
    python3 chunking_engine.py report.pdf --strategy parent_child --size 300 --overlap 30
    python3 chunking_engine.py notes.md --strategy semantic --contextual-headers

Strategies: fixed, recursive, token, semantic, structure, markdown, parent_child,
sliding_window, table, code. --size is characters (tokens for "token").
Exit 2 on an unknown strategy or invalid sizes.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.chunking import DESCRIPTIONS, STRATEGIES, chunk_document, chunk_stats, overlap_report
from ragkit.retrieval import contextual_header

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--list", action="store_true", help="list the strategies and exit")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--contextual-headers", action="store_true",
                    help="show the title/section header that contextual retrieval prepends before embedding")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.list:
        if a.json:
            _cli.dump(DESCRIPTIONS)
        else:
            width = max(map(len, STRATEGIES))
            for name in STRATEGIES:
                print(f"{name:<{width}}  {DESCRIPTIONS.get(name, '')}")
        return 0
    if not a.file:
        ap.error("FILE is required (or use --list)")
    if a.strategy.replace("-", "_") not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy '{a.strategy}'. Choose from: {', '.join(STRATEGIES)}")
    if a.size < 1 or a.overlap < 0 or a.overlap >= a.size:
        raise ValueError("need --size >= 1 and 0 <= --overlap < --size")
    docs = _cli.load_docs([a.file])
    chunks = []
    for d in docs:
        chunks.extend(chunk_document(d, a.strategy, size=a.size, overlap=a.overlap))
    stats = chunk_stats(chunks)
    ov = overlap_report(chunks, {d.id: len(d.text) for d in docs})
    if a.json:
        rows = []
        for c in chunks:
            row = {"id": c.id, "index": c.index, "start": c.start, "end": c.end, "chars": len(c.text),
                   "tokens": c.metadata.get("token_count"), "parent_id": c.parent_id,
                   "is_parent": bool(c.metadata.get("is_parent")), "section": c.metadata.get("section"),
                   "text": c.text}
            if a.contextual_headers:
                row["contextual_header"] = contextual_header(c)
            rows.append(row)
        _cli.dump({"file": a.file, "strategy": a.strategy, "size": a.size, "overlap": a.overlap,
                   "stats": stats, "overlap_report": ov, "chunks": rows})
        return 0
    for c in chunks:
        kind = "parent" if c.metadata.get("is_parent") else "chunk"
        extra = f" parent={c.parent_id}" if c.parent_id else ""
        print(f"--- {kind} {c.id} [{c.start}:{c.end}] {len(c.text)} chars, "
              f"{c.metadata.get('token_count')} tokens{extra}")
        if a.contextual_headers:
            print(f"    header: {contextual_header(c)}")
        print(c.text.strip())
    print(f"\n{stats.get('chunks', 0)} chunks (+{stats.get('parents', 0)} parents); "
          f"tokens {stats.get('tokens', {})}; coverage {ov['coverage']:.0%}, "
          f"mean overlap {ov['mean_overlap_chars']} chars, gaps {ov['gaps']}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
