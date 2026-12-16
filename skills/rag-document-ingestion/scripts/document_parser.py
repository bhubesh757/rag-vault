#!/usr/bin/env python3
"""Parse a document's structure: headings with their path, paragraphs, lists, tables and code blocks.

Examples:
    python3 document_parser.py ../../../shared/sample_corpus/products.md
    python3 document_parser.py ../../../shared/sample_corpus/products.md --tables --json
    python3 document_parser.py handbook.pdf --outline

--tables prints every table as rows (first row = header), from the loader
(csv, xlsx, html, docx, pdf) or from markdown pipe tables.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.ingestion import extract_tables, parse_structure

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--tables", action="store_true", help="extract tables")
    ap.add_argument("--outline", action="store_true", help="print only the heading outline")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    docs = _cli.load_docs([a.file])
    out = []
    for d in docs:
        secs = parse_structure(d)
        item = {"id": d.id, "source": d.source, "format": d.metadata.get("format"),
                "sections": [s.model_dump() for s in secs],
                "counts": {k: sum(1 for s in secs if s.kind == k) for k in sorted({s.kind for s in secs})}}
        if a.tables:
            item["tables"] = extract_tables(d)
        out.append(item)
    if a.json:
        _cli.dump(out[0] if len(out) == 1 else out)
        return 0
    for item in out:
        print(f"=== {item['source']} ({item['format']}): {item['counts']}")
        for s in item["sections"]:
            if s["kind"] == "heading":
                print(f"{'  ' * max(0, s['level'] - 1)}# {s['text'].lstrip('#').strip()}")
            elif not a.outline:
                path = " > ".join(s["heading_path"]) or "-"
                text = " ".join(s["text"].split())
                print(f"    [{s['kind']}] ({path}) {text[:100]}{'...' if len(text) > 100 else ''}")
        for i, t in enumerate(item.get("tables", []), 1):
            print(f"\n  table {i}: {len(t)} rows x {len(t[0]) if t else 0} columns")
            for row in t[:8]:
                print("    | " + " | ".join(map(str, row)) + " |")
            if len(t) > 8:
                print(f"    ... {len(t) - 8} more rows")
    return 0


if __name__ == "__main__":
    _cli.run(main)
