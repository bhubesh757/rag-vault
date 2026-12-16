#!/usr/bin/env python3
"""Load files, folders or URLs into ragkit Documents (pdf, docx, csv, xlsx, html, md, txt, json, images via OCR).

Examples:
    python3 document_loader.py ../../../shared/sample_corpus --recursive
    python3 document_loader.py report.pdf notes.docx --json
    python3 document_loader.py --url https://example.com/handbook.html --allow example.com
    python3 document_loader.py docs/ --recursive --json --text      # include the full text

Unsupported or unreadable files are skipped with a warning and listed under
"errors". Exit 2 when nothing could be loaded, 3 when a format needs a missing
package (pypdf, python-docx, openpyxl, pytesseract). URLs are checked against
private-network addresses and the optional --allow domain list.
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.errors import IngestionError
from ragkit.ingestion import LOADERS, load_path, load_url

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", metavar="PATH")
    ap.add_argument("--recursive", action="store_true", help="descend into sub-folders")
    ap.add_argument("--url", action="append", default=[], help="fetch a URL (repeatable)")
    ap.add_argument("--allow", action="append", default=[], help="allowed domain for --url (repeatable)")
    ap.add_argument("--text", action="store_true", help="include full text in --json output")
    ap.add_argument("--formats", action="store_true", help="list supported file extensions and exit")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.formats:
        print(" ".join(sorted(LOADERS)))
        return 0
    if not a.paths and not a.url:
        ap.error("give at least one PATH or --url")
    docs, errors = [], []
    for p in a.paths:
        if not Path(p).exists():
            raise IngestionError(f"path not found: {p}")
        docs.extend(load_path(p, recursive=a.recursive))
        errors.extend(getattr(load_path, "errors", []))
    for u in a.url:
        docs.extend(load_url(u, allowlist=a.allow or None))
    if not docs:
        raise IngestionError("no documents loaded" + (f"; errors: {errors}" if errors else ""))
    rows = []
    for d in docs:
        md = {k: v for k, v in d.metadata.items() if k not in ("tables", "page_offsets", "hidden_text")}
        row = {"id": d.id, "source": d.source, "format": d.metadata.get("format"), "title": d.metadata.get("title"),
               "chars": len(d.text), "tables": len(d.metadata.get("tables") or []), "metadata": md}
        if a.text:
            row["text"] = d.text
        else:
            row["preview"] = " ".join(d.text.split())[:160]
        rows.append(row)
    if a.json:
        _cli.dump({"documents": rows, "count": len(rows), "errors": errors})
        return 0
    for r in rows:
        print(f"{r['id']:<32} {r['format'] or '?':<9} {r['chars']:>7} chars  {r['source']}")
        print(f"{'':<32} title: {r['title']}")
    print(f"\n{len(rows)} documents loaded" + (f", {len(errors)} skipped:" if errors else ""))
    for e in errors:
        print(f"  skipped {e}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
