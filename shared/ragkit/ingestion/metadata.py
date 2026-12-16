"""Metadata extraction: title, format, language guess, counts, dates, headings, sha256."""
from __future__ import annotations

import re
from typing import Any

from ..models import Document
from ..textutil import sha256
from .parser import parse_structure

_DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b\d{1,2}/\d{1,2}/\d{4}\b",
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{4}\b",
    r"\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]* \d{4}\b",
]
_LANG_HINTS = {
    "en": {"the", "and", "is", "of", "to", "in", "for", "with", "on", "that"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "las", "por", "para"},
    "fr": {"le", "la", "les", "de", "et", "des", "est", "pour", "dans", "une"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "mit", "den", "für", "von"},
    "pt": {"o", "a", "de", "que", "e", "do", "da", "em", "para", "não"},
}


def guess_language(text: str) -> str:
    """Very small stopword-vote language guess; 'unknown' when unsure."""
    words = re.findall(r"[a-zà-ÿ]+", text.lower()[:20000])
    if len(words) < 5:
        return "unknown"
    scores = {lang: sum(1 for w in words if w in hints) for lang, hints in _LANG_HINTS.items()}
    lang, best = max(scores.items(), key=lambda kv: kv[1])
    return lang if best >= max(3, len(words) * 0.03) else "unknown"


def extract_metadata(doc: Document) -> dict[str, Any]:
    """Return a metadata dict derived from the document text plus loader metadata."""
    text = doc.text
    sections = parse_structure(doc)
    headings = [s.text.lstrip("#").strip() for s in sections if s.kind == "heading"]
    dates: list[str] = []
    for pat in _DATE_PATTERNS:
        for m in re.findall(pat, text):
            if m not in dates:
                dates.append(m)
    title = doc.metadata.get("title") or (headings[0] if headings else None)
    if not title:
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        title = first[:80] or doc.id
    return {
        "title": title,
        "format": doc.metadata.get("format", "text"),
        "language": guess_language(text),
        "word_count": len(re.findall(r"\w+", text)),
        "char_count": len(text),
        "line_count": text.count("\n") + 1 if text else 0,
        "dates": dates[:20],
        "headings": headings[:50],
        "tables": sum(1 for s in sections if s.kind == "table"),
        "code_blocks": sum(1 for s in sections if s.kind == "code"),
        "sha256": sha256(text),
        "source": doc.source,
    }
