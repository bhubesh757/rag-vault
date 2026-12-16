#!/usr/bin/env python3
"""Find exact and near-duplicate documents (MinHash + LSH over word shingles) before indexing.

Examples:
    python3 deduplicator.py ../data/dup
    python3 deduplicator.py docs/ --threshold 0.8 --json
    python3 deduplicator.py docs/ --threshold 0.9 --keep-list keep.txt

Near duplicates are pairs whose estimated Jaccard similarity of 5-word shingles
is >= --threshold. --keep-list writes the sources to index (first of each
duplicate cluster kept). --fail-on-duplicates exits 1 when any are found (CI gate).
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.ingestion import dedupe, exact_duplicates, near_duplicates

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--keep-list", help="write the sources to keep (one per line)")
    ap.add_argument("--fail-on-duplicates", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not 0 < a.threshold <= 1:
        raise ValueError("--threshold must be in (0, 1]")
    docs = _cli.load_docs(a.paths)
    src = {d.id: d.source for d in docs}
    exact = exact_duplicates(docs)
    near = [p for p in near_duplicates(docs, threshold=a.threshold)]
    kept, removed = dedupe(docs, threshold=a.threshold)
    if a.keep_list:
        Path(a.keep_list).write_text("\n".join(d.source for d in kept) + "\n", encoding="utf-8")
    result = {"documents": len(docs), "threshold": a.threshold,
              "exact_groups": [[src[i] for i in g] for g in exact],
              "near_pairs": [{"a": src[x], "b": src[y], "similarity": s} for x, y, s in near],
              "keep": [d.source for d in kept], "remove": [src[i] for i in removed]}
    if a.json:
        _cli.dump(result)
    else:
        print(f"{len(docs)} documents, threshold {a.threshold}")
        for g in result["exact_groups"]:
            print("exact duplicates: " + ", ".join(map(_cli.short_source, g)))
        for p in result["near_pairs"]:
            print(f"near duplicate:   {_cli.short_source(p['a'])} ~ {_cli.short_source(p['b'])}  "
                  f"(jaccard {p['similarity']:.2f})")
        print(f"keep {len(kept)}, drop {len(removed)}: {', '.join(map(_cli.short_source, result['remove'])) or '-'}")
    return 1 if a.fail_on_duplicates and removed else 0


if __name__ == "__main__":
    _cli.run(main)
