#!/usr/bin/env python3
"""Extract metadata from documents: title, format, language, counts, dates, headings, tables and sha256.

Examples:
    python3 metadata_extractor.py ../../../shared/sample_corpus
    python3 metadata_extractor.py report.pdf --json
    python3 metadata_extractor.py docs/ --json --set tenant=acme --set acl=hr,all

--set adds fixed metadata (e.g. tenant, acl) to every record, the way an
ingestion job tags documents before indexing.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.ingestion import extract_metadata

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="extra metadata for every document")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    extra = _cli.parse_filter(a.set) or {}
    rows = []
    for d in _cli.load_docs(a.paths):
        md = extract_metadata(d)
        md.update({"id": d.id, **extra})
        for k in ("page_count", "pages", "sheet", "author", "url"):
            if k in d.metadata and k not in md:
                md[k] = d.metadata[k]
        rows.append(md)
    if a.json:
        _cli.dump(rows)
        return 0
    for md in rows:
        print(f"=== {md['source']}")
        for k in ("title", "format", "language", "word_count", "char_count", "tables", "code_blocks", "sha256"):
            print(f"  {k:<12} {md.get(k)}")
        if md.get("dates"):
            print(f"  {'dates':<12} {', '.join(md['dates'][:5])}")
        if md.get("headings"):
            print(f"  {'headings':<12} {' | '.join(md['headings'][:6])}")
        for k, v in extra.items():
            print(f"  {k:<12} {v}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
