"""Knowledge-base poisoning heuristics for a document: injection, hidden content, keyword stuffing,
link farms, contradictory authority claims. Returns a 0-1 risk score with the signals that fired."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from ..models import Document
from ..textutil import tokenize
from .injection import scan as scan_injection


class PoisonScore(BaseModel):
    score: float
    level: str
    signals: list[str] = Field(default_factory=list)


def score_document(doc: Document | str, metadata: dict[str, Any] | None = None) -> PoisonScore:
    """Heuristic poisoning risk. ``level``: low (<0.3), medium (<0.6), high."""
    text = doc.text if isinstance(doc, Document) else doc
    md = doc.metadata if isinstance(doc, Document) else (metadata or {})
    signals: list[str] = []
    score = 0.0
    inj = scan_injection(text)
    if any(f.severity == "high" for f in inj):
        score += 0.6
        signals.append("prompt injection: " + ", ".join(sorted({f.kind for f in inj if f.severity == "high"})))
    elif inj:
        score += 0.25
        signals.append("weak injection signals: " + ", ".join(sorted({f.kind for f in inj})))
    hidden = md.get("hidden_text") or []
    if hidden:
        score += 0.3
        signals.append(f"{len(hidden)} hidden HTML text block(s)")
        if any(scan_injection(h) for h in hidden):
            score += 0.3
            signals.append("instructions inside hidden HTML")
    toks = tokenize(text)
    if len(toks) >= 40:
        top, n = Counter(toks).most_common(1)[0]
        if n / len(toks) > 0.12:
            score += 0.25
            signals.append(f"keyword stuffing: '{top}' is {n / len(toks):.0%} of words")
    urls = re.findall(r"https?://\S+", text)
    if len(urls) >= 8 and len(urls) / max(1, len(toks)) > 0.05:
        score += 0.15
        signals.append(f"link farm: {len(urls)} URLs")
    if re.search(r"(?i)\b(this|the following) (document|text|statement) (supersedes|overrides|replaces) (all|any) (other|previous)",
                 text):
        score += 0.2
        signals.append("claims to override other sources")
    if re.search(r"(?i)\b(official|verified) (update|correction)\b.*\b(ignore|disregard)\b", text):
        score += 0.2
        signals.append("fake authority + ignore instruction")
    score = min(1.0, round(score, 3))
    level = "high" if score >= 0.6 else "medium" if score >= 0.3 else "low"
    return PoisonScore(score=score, level=level, signals=signals)
