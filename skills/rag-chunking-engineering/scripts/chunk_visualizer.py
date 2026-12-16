#!/usr/bin/env python3
"""Show chunk boundaries over the original text, as terminal markers or a colour-coded HTML page.

Examples:
    python3 chunk_visualizer.py ../../../shared/sample_corpus/refund_policy.md --strategy recursive
    python3 chunk_visualizer.py doc.md --strategy fixed --size 200 --overlap 40 --html chunks.html

Text mode marks each chunk start with ⟦n⟧ and its end with ⟦/n⟧. The HTML page
colours each chunk, stripes overlaps and greys out text no chunk covers (gaps).
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.chunking import STRATEGIES, chunk_document, overlap_report, visualize

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--html", metavar="OUT", help="write an HTML page instead of printing markers")
    a = ap.parse_args()
    if a.strategy.replace("-", "_") not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy '{a.strategy}'. Choose from: {', '.join(STRATEGIES)}")
    docs = _cli.load_docs([a.file])
    pages = []
    for d in docs:
        chunks = chunk_document(d, a.strategy, size=a.size, overlap=a.overlap)
        ov = overlap_report(chunks, {d.id: len(d.text)})
        if a.html:
            pages.append(visualize(d.text, chunks, fmt="html"))
        else:
            print(f"=== {d.source}: {len([c for c in chunks if not c.metadata.get('is_parent')])} chunks, "
                  f"coverage {ov['coverage']:.0%}")
            print(visualize(d.text, chunks, fmt="text"))
    if a.html:
        html = pages[0] if len(pages) == 1 else "\n<hr>\n".join(pages)
        Path(a.html).parent.mkdir(parents=True, exist_ok=True)
        Path(a.html).write_text(html, encoding="utf-8")
        print(f"wrote {a.html} ({len(docs)} document(s), strategy {a.strategy})")
    return 0


if __name__ == "__main__":
    _cli.run(main)
