"""Chunk analysis: statistics, overlap/gap report and visualisation (text or HTML)."""
from __future__ import annotations

import html
from typing import Any

from ..models import Chunk
from ..textutil import percentile
from ..tokens import count_tokens


def chunk_stats(chunks: list[Chunk], model: str = "cl100k_base") -> dict[str, Any]:
    """Counts and size distribution (chars and tokens) of a chunk list."""
    real = [c for c in chunks if not c.metadata.get("is_parent")]
    chars = [len(c.text) for c in real]
    toks = [c.metadata.get("token_count") or count_tokens(c.text, model) for c in real]
    if not real:
        return {"chunks": 0, "parents": len(chunks)}

    def dist(vals: list[int]) -> dict[str, float]:
        return {"min": min(vals), "max": max(vals), "mean": round(sum(vals) / len(vals), 1),
                "p50": round(percentile(vals, 50), 1), "p95": round(percentile(vals, 95), 1)}

    return {
        "chunks": len(real),
        "parents": len(chunks) - len(real),
        "documents": len({c.doc_id for c in real}),
        "chars": dist(chars),
        "tokens": dist(toks),
        "total_tokens": sum(toks),
        "tiny_chunks": sum(1 for n in chars if n < 50),
        "empty_chunks": sum(1 for c in real if not c.text.strip()),
    }


def overlap_report(chunks: list[Chunk], text_lengths: dict[str, int] | None = None) -> dict[str, Any]:
    """Overlap between consecutive chunks of each document, gaps (uncovered text) and coverage."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        if c.metadata.get("is_parent"):
            continue
        by_doc.setdefault(c.doc_id, []).append(c)
    overlaps: list[int] = []
    gaps: list[int] = []
    covered = 0
    total = 0
    for doc_id, cs in by_doc.items():
        cs = sorted(cs, key=lambda c: (c.start, c.end))
        cov_end = 0
        cov = 0
        for prev, cur in zip(cs, cs[1:]):
            overlaps.append(max(0, prev.end - cur.start))
            gap = cur.start - prev.end
            if gap > 0:
                gaps.append(gap)
        for c in cs:
            s = max(c.start, cov_end)
            if c.end > s:
                cov += c.end - s
                cov_end = c.end
        length = (text_lengths or {}).get(doc_id) or max(c.end for c in cs)
        covered += min(cov, length)
        total += length
    return {
        "pairs": len(overlaps),
        "mean_overlap_chars": round(sum(overlaps) / len(overlaps), 1) if overlaps else 0.0,
        "max_overlap_chars": max(overlaps) if overlaps else 0,
        "gaps": len([g for g in gaps if g > 2]),
        "gap_chars": sum(g for g in gaps if g > 2),
        "coverage": round(covered / total, 4) if total else 0.0,
    }


_COLORS = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]


def visualize(text: str, chunks: list[Chunk], fmt: str = "text") -> str:
    """Show chunk boundaries over the original text.

    ``text``: ``⟦n⟧`` before each chunk start and ``⟦/n⟧`` after each end.
    ``html``: a standalone HTML page with each chunk in its own colour (overlaps striped).
    """
    real = sorted([c for c in chunks if not c.metadata.get("is_parent")], key=lambda c: c.start)
    if fmt == "text":
        marks: dict[int, list[str]] = {}
        for c in real:
            marks.setdefault(c.start, []).append(f"⟦{c.index}⟧")
            marks.setdefault(c.end, []).insert(0, f"⟦/{c.index}⟧")
        out = []
        for i in range(len(text) + 1):
            if i in marks:
                out.append("".join(marks[i]))
            if i < len(text):
                out.append(text[i])
        return "".join(out)
    if fmt != "html":
        raise ValueError("fmt must be 'text' or 'html'")
    owners: list[list[int]] = [[] for _ in range(len(text))]
    for c in real:
        for i in range(max(0, c.start), min(len(text), c.end)):
            owners[i].append(c.index)
    parts = []
    i = 0
    while i < len(text):
        j = i
        while j < len(text) and owners[j] == owners[i]:
            j += 1
        seg = html.escape(text[i:j])
        own = owners[i]
        if not own:
            parts.append(f'<span class="gap">{seg}</span>')
        elif len(own) == 1:
            parts.append(f'<span style="background:{_COLORS[own[0] % len(_COLORS)]}" title="chunk {own[0]}">{seg}</span>')
        else:
            parts.append(f'<span class="ov" title="overlap: chunks {", ".join(map(str, own))}">{seg}</span>')
        i = j
    rows = "".join(f"<tr><td>{c.index}</td><td>{c.start}-{c.end}</td><td>{len(c.text)}</td>"
                   f"<td>{html.escape(str(c.metadata.get('section', '')))}</td></tr>" for c in real)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Chunk visualisation</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem}"
            "pre{white-space:pre-wrap;line-height:1.5;border:1px solid #ddd;padding:1rem}"
            ".ov{background:repeating-linear-gradient(45deg,#fca5a5,#fca5a5 4px,#fde68a 4px,#fde68a 8px)}"
            ".gap{background:#e5e7eb;color:#6b7280}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 8px}"
            "</style></head><body><h1>Chunk visualisation</h1>"
            f"<p>{len(real)} chunks. Striped = overlap, grey = not covered by any chunk.</p>"
            f"<pre>{''.join(parts)}</pre><h2>Chunks</h2><table><tr><th>#</th><th>span</th><th>chars</th>"
            f"<th>section</th></tr>{rows}</table></body></html>")
