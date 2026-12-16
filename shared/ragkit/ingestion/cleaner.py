"""Text cleaning: unicode normalisation, de-hyphenation, whitespace and boilerplate removal."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
_BIDI = re.compile("[‪-‮⁦-⁩]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_BOILERPLATE = [
    re.compile(r"(?im)^\s*page \d+( of \d+)?\s*$"),
    re.compile(r"(?im)^\s*(confidential|all rights reserved|copyright ©?.*\d{4}.*)\s*$"),
    re.compile(r"(?im)^\s*(click here to unsubscribe|this email was sent to .*)\s*$"),
]


def clean_text(text: str, *, collapse_whitespace: bool = True, fix_hyphenation: bool = True,
               strip_boilerplate: bool = True, normalize_unicode: bool = True,
               remove_repeated_lines: bool = True) -> str:
    """Return a cleaned copy of ``text``.

    - NFKC unicode normalisation; zero-width and bidi control characters removed
    - words split across lines with a hyphen re-joined
    - page numbers / copyright footers removed, and lines repeated on many pages
      (running headers/footers) dropped when the text is long
    - runs of spaces collapsed; at most one blank line between paragraphs
    Markdown tables and code fences keep their line structure.
    """
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _BIDI.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if fix_hyphenation:
        text = _HYPHEN_BREAK.sub(r"\1\2", text)
    if strip_boilerplate:
        for pat in _BOILERPLATE:
            text = pat.sub("", text)
        if remove_repeated_lines:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if len(lines) > 60:
                counts = Counter(lines)
                repeated = {ln for ln, c in counts.items()
                            if c >= 4 and len(ln) < 80 and not ln.startswith(("|", "#", "-", "```"))}
                if repeated:
                    text = "\n".join(ln for ln in text.splitlines() if ln.strip() not in repeated)
    if collapse_whitespace:
        out, in_code = [], False
        for line in text.split("\n"):
            if line.strip().startswith("```"):
                in_code = not in_code
            if in_code or line.lstrip().startswith("|"):
                out.append(line.rstrip())
            else:  # keep indentation, collapse inner runs of spaces
                out.append(re.sub(r"(?<=\S)[ \t]{2,}", " ", line).rstrip())
        text = "\n".join(out)
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
