#!/usr/bin/env python3
"""Clean extracted text: unicode, zero-width characters, hyphenation, boilerplate, repeated headers and whitespace.

Examples:
    python3 document_cleaner.py ../data/messy.txt
    python3 document_cleaner.py ../data/messy.txt --out clean.txt
    python3 document_cleaner.py scan.pdf --out scan.txt --keep-boilerplate --diff

Text files are cleaned from their raw bytes; other formats are loaded first.
The summary (characters removed, lines dropped) goes to stderr when the
cleaned text is printed to stdout.
"""
import _bootstrap  # noqa: F401

import argparse
import difflib
import sys
from pathlib import Path

from ragkit.ingestion import clean_text, load_file

import _cli

RAW_TEXT = {".txt", ".md", ".markdown", ".text", ".log", ".rst"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--out", help="write the cleaned text here instead of stdout")
    ap.add_argument("--keep-boilerplate", action="store_true", help="do not strip page numbers/footers")
    ap.add_argument("--keep-hyphenation", action="store_true")
    ap.add_argument("--keep-whitespace", action="store_true")
    ap.add_argument("--diff", action="store_true", help="print a unified diff of the changes")
    a = ap.parse_args()
    p = Path(a.file)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    if p.suffix.lower() in RAW_TEXT:
        raw = p.read_bytes().decode("utf-8", errors="replace")
    else:
        raw = "\n\n".join(d.text for d in load_file(p))
    cleaned = clean_text(raw, collapse_whitespace=not a.keep_whitespace, fix_hyphenation=not a.keep_hyphenation,
                         strip_boilerplate=not a.keep_boilerplate)
    summary = (f"cleaned {p.name}: {len(raw)} -> {len(cleaned)} chars "
               f"({len(raw) - len(cleaned)} removed), {raw.count(chr(10)) + 1} -> {cleaned.count(chr(10)) + 1} lines")
    if a.diff:
        sys.stdout.writelines(difflib.unified_diff(raw.splitlines(True), (cleaned + "\n").splitlines(True),
                                                   "original", "cleaned"))
        print()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(cleaned + "\n", encoding="utf-8")
        print(f"{summary}; wrote {a.out}")
    else:
        if not a.diff:
            print(cleaned)
        print(summary, file=sys.stderr)
    return 0


if __name__ == "__main__":
    _cli.run(main)
