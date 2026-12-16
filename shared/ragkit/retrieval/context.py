"""Context assembly: token budget, dedupe, ordering, compression, parent expansion, contextual headers."""
from __future__ import annotations

from typing import Callable, Literal

from pydantic import BaseModel, Field

from ..models import Chunk, SearchHit
from ..textutil import split_sentences, tokenize
from ..tokens import count_tokens


class ContextBundle(BaseModel):
    """The prompt context and which chunks made it in."""

    text: str
    chunk_ids: list[str] = Field(default_factory=list)
    tokens: int = 0
    dropped: list[str] = Field(default_factory=list)


def _header(c: Chunk) -> str:
    parts = [f"[{c.id}]", f"source={c.metadata.get('source', c.doc_id).split('/')[-1]}"]
    if c.metadata.get("section"):
        parts.append(f"section={c.metadata['section']}")
    if c.metadata.get("page"):
        parts.append(f"page={c.metadata['page']}")
    return " ".join(parts)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def build_context(hits: list[SearchHit], max_tokens: int = 3000, dedupe: bool = True,
                  order: Literal["relevance", "source"] = "relevance", model: str = "cl100k_base") -> ContextBundle:
    """Pack hits into a ``[chunk_id]``-headed context within ``max_tokens``.

    ``dedupe`` drops repeated ids and near-identical text (Jaccard > 0.9).
    ``order="source"`` regroups the selected chunks by document and position, which reads
    better for long answers; ``relevance`` keeps the best first (mitigates lost-in-the-middle
    when combined with a small k).
    """
    picked: list[SearchHit] = []
    dropped: list[str] = []
    used = 0
    for h in hits:
        c = h.chunk
        if dedupe and (any(p.chunk.id == c.id for p in picked) or
                       any(_jaccard(p.chunk.text, c.text) > 0.9 for p in picked)):
            dropped.append(c.id)
            continue
        block = f"{_header(c)}\n{c.text}\n"
        t = count_tokens(block, model)
        if used + t > max_tokens:
            dropped.append(c.id)
            continue
        picked.append(h)
        used += t
    if order == "source":
        picked.sort(key=lambda h: (h.chunk.metadata.get("source", h.chunk.doc_id), h.chunk.doc_id,
                                   h.chunk.index, h.chunk.start))
    text = "\n".join(f"{_header(h.chunk)}\n{h.chunk.text}\n" for h in picked).strip()
    return ContextBundle(text=text, chunk_ids=[h.chunk.id for h in picked], tokens=used, dropped=dropped)


def compress(hits: list[SearchHit], query: str, min_overlap: int = 1, keep_best: bool = True) -> list[SearchHit]:
    """Keep only sentences that share at least ``min_overlap`` content words with the query.

    Extractive, deterministic contextual compression; a hit with no matching sentence
    keeps its best sentence (``keep_best``) or is removed.
    """
    q = set(tokenize(query))
    out = []
    for h in hits:
        text = h.chunk.text
        spans = split_sentences(text)
        scored = [(len(q & set(tokenize(text[s:e]))), s, e) for s, e in spans]
        keep = [(s, e) for n, s, e in scored if n >= min_overlap]
        if not keep:
            if not keep_best or not scored:
                continue
            best = max(scored, key=lambda x: x[0])
            keep = [(best[1], best[2])]
        new = " ".join(text[s:e] for s, e in keep)
        c = h.chunk.model_copy(update={"text": new, "metadata": {**h.chunk.metadata, "compressed": True,
                                                                  "original_chars": len(text)}})
        out.append(h.model_copy(update={"chunk": c}))
    return out


def expand_to_parents(hits: list[SearchHit],
                      parent_lookup: dict[str, Chunk] | Callable[[list[str]], list[Chunk]]) -> list[SearchHit]:
    """Replace child hits by their parent chunk (small-to-big retrieval), keeping the best score per parent."""
    ids = [h.chunk.parent_id for h in hits if h.chunk.parent_id]
    if not ids:
        return hits
    if callable(parent_lookup):
        parents = {p.id: p for p in parent_lookup(list(dict.fromkeys(ids)))}
    else:
        parents = parent_lookup
    out: list[SearchHit] = []
    seen: set[str] = set()
    for h in hits:
        pid = h.chunk.parent_id
        if pid and pid in parents:
            if pid in seen:
                continue
            seen.add(pid)
            p = parents[pid]
            p = p.model_copy(update={"metadata": {**p.metadata, "expanded_from": h.chunk.id}})
            out.append(h.model_copy(update={"chunk": p}))
        else:
            if h.chunk.id not in seen:
                seen.add(h.chunk.id)
                out.append(h)
    for r, h in enumerate(out):
        h.rank = r
    return out


def contextual_header(chunk: Chunk) -> str:
    """Contextual-retrieval header: document title and section, prepended to the chunk text before embedding."""
    title = chunk.metadata.get("title") or chunk.metadata.get("source", chunk.doc_id)
    lines = [f"Document: {title}"]
    if chunk.metadata.get("section"):
        lines.append(f"Section: {chunk.metadata['section']}")
    return "\n".join(lines) + "\n\n"


def contextualize(chunk: Chunk) -> str:
    """Text to embed for a chunk with contextual retrieval enabled."""
    return contextual_header(chunk) + chunk.text


def context_tokens(bundle: ContextBundle) -> int:
    return bundle.tokens or count_tokens(bundle.text)
