"""Chunking strategies.

``chunk_document(doc, strategy, **opts)`` dispatches through ``STRATEGIES``.
Every strategy returns ``Chunk`` objects with character offsets into
``doc.text`` (``start``/``end``), ids ``f"{doc.id}#{index}"`` and inherited
document metadata (tenant, acl, source, title, ...). ``parent_child`` also
returns parent chunks with ids ``f"{doc.id}#p{n}"`` and ``metadata["is_parent"]``.

Common options: ``size`` (characters, or tokens for ``token``), ``overlap``.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from ..errors import ConfigError
from ..models import Chunk, Document
from ..textutil import split_sentences
from ..tokens import count_tokens

_DROP_META = {"tables", "page_offsets", "hidden_text", "headings", "columns"}

Span = tuple[int, int]


# ---------------------------------------------------------------- helpers
def _base_meta(doc: Document) -> dict[str, Any]:
    md = {k: v for k, v in doc.metadata.items() if k not in _DROP_META}
    md["source"] = doc.source
    md["doc_id"] = doc.id
    return md


def _page_for(doc: Document, start: int) -> int | None:
    offs = doc.metadata.get("page_offsets")
    if not offs:
        return None
    page = 1
    for i, o in enumerate(offs):
        if start >= o:
            page = i + 1
    return page


def _make_chunks(doc: Document, spans: list[Span], strategy: str,
                 extra: list[dict[str, Any]] | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    base = _base_meta(doc)
    for i, (s, e) in enumerate(spans):
        text = doc.text[s:e]
        if not text.strip():
            continue
        md = dict(base)
        md["strategy"] = strategy
        page = _page_for(doc, s)
        if page is not None:
            md["page"] = page
        if extra and i < len(extra):
            md.update(extra[i])
        idx = len(chunks)
        chunks.append(Chunk(id=f"{doc.id}#{idx}", doc_id=doc.id, text=text.strip(), index=idx,
                            start=s, end=e, metadata=md))
    return chunks


def _check(size: int, overlap: int) -> None:
    if size <= 0:
        raise ConfigError("size must be > 0")
    if overlap < 0 or overlap >= size:
        raise ConfigError(f"overlap must be >= 0 and < size (got size={size}, overlap={overlap})")


def _windows(spans: list[Span], size: int, overlap: int) -> list[Span]:
    """Merge consecutive small spans into windows of <= size chars, carrying ~overlap chars back."""
    out: list[Span] = []
    i = 0
    n = len(spans)
    while i < n:
        start = spans[i][0]
        j = i
        end = spans[i][1]
        while j + 1 < n and spans[j + 1][1] - start <= size:
            j += 1
            end = spans[j][1]
        out.append((start, end))
        if j + 1 >= n:
            break
        # step back so the next window starts ~overlap chars before this end
        k = j + 1
        if overlap > 0:
            while k - 1 > i and end - spans[k - 1][0] <= overlap:
                k -= 1
        i = max(i + 1, k)
    return out


_FENCE = re.compile(r"(?ms)^[ \t]*(```|~~~)[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_TABLE_ROW = re.compile(r"(?m)^[ \t]*\|.*\|[ \t]*$")


def protected_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Spans that must never be split: fenced code blocks and markdown tables (2+ consecutive ``|`` rows)."""
    end = len(text) if end is None else end
    spans = [(m.start(), m.end()) for m in _FENCE.finditer(text, start, end)]
    rows = [(m.start(), m.end()) for m in _TABLE_ROW.finditer(text, start, end)
            if not any(s <= m.start() < e for s, e in spans)]
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and text[rows[j][1]:rows[j + 1][0]] == "\n":
            j += 1
        if j > i:
            spans.append((rows[i][0], rows[j][1]))
        i = j + 1
    return sorted(spans)


def _split_protected(text: str, start: int, end: int, size: int, seps: list[str]) -> list[Span]:
    """Like ``_split_recursive`` but code fences and tables stay whole (even when larger than ``size``)."""
    out: list[Span] = []
    pos = start
    for s, e in protected_spans(text, start, end):
        if s > pos:
            out.extend(_split_recursive(text, pos, s, size, seps))
        out.append((s, e))
        pos = e
    if pos < end:
        out.extend(_split_recursive(text, pos, end, size, seps))
    return [sp for sp in out if sp[1] > sp[0]]


# ---------------------------------------------------------------- strategies
def fixed(doc: Document, size: int = 500, overlap: int = 50, **_: Any) -> list[Chunk]:
    """Fixed-size character windows; ignores word and sentence boundaries."""
    _check(size, overlap)
    n = len(doc.text)
    step = size - overlap
    spans = [(s, min(s + size, n)) for s in range(0, max(n, 1), step) if s < n]
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] <= overlap:
        spans.pop()
    return _make_chunks(doc, spans, "fixed")


DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _split_recursive(text: str, start: int, end: int, size: int, seps: list[str]) -> list[Span]:
    if end - start <= size:
        return [(start, end)]
    for idx, sep in enumerate(seps):
        if sep not in text[start:end]:
            continue
        pieces: list[Span] = []
        pos = start
        while pos < end:
            k = text.find(sep, pos, end)
            if k == -1:
                pieces.append((pos, end))
                break
            pieces.append((pos, k + len(sep)))
            pos = k + len(sep)
        out: list[Span] = []
        for s, e in pieces:
            if e - s > size:
                out.extend(_split_recursive(text, s, e, size, seps[idx + 1:]))
            else:
                out.append((s, e))
        return out
    return [(s, min(s + size, end)) for s in range(start, end, size)]


def recursive(doc: Document, size: int = 500, overlap: int = 50,
              separators: list[str] | None = None, **_: Any) -> list[Chunk]:
    """Split on paragraphs, then lines, sentences, words; merge pieces up to ``size`` with ``overlap``."""
    _check(size, overlap)
    pieces = _split_recursive(doc.text, 0, len(doc.text), size, separators or DEFAULT_SEPARATORS)
    return _make_chunks(doc, _windows(pieces, size, overlap), "recursive")


def token(doc: Document, size: int = 256, overlap: int = 32, model: str = "cl100k_base", **_: Any) -> list[Chunk]:
    """Windows of ``size`` tokens (tiktoken when available, else word-level estimate)."""
    _check(size, overlap)
    from ..tokens import tokenize as tok
    toks, exact = tok(doc.text, model)
    spans: list[Span] = []
    if exact:
        import tiktoken  # noqa: F401 - only reached when tokenize returned exact tokens
        from ..tokens import _encoding
        enc = _encoding(model)
        # map token index -> char offset by cumulative decoding (bytes may split chars; clamp)
        offsets, pos = [], 0
        for t in toks:
            offsets.append(pos)
            pos += len(enc.decode([t]))
        offsets.append(len(doc.text))
        for s in range(0, len(toks), size - overlap):
            e = min(s + size, len(toks))
            spans.append((min(offsets[s], len(doc.text)), min(offsets[e], len(doc.text))))
            if e == len(toks):
                break
    else:
        from ..tokens import estimate_tokens
        words = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", doc.text)]
        cost = [estimate_tokens(doc.text[a:b]) for a, b in words]
        s = 0
        while s < len(words):
            e, used = s, 0
            while e < len(words) and (used + cost[e] <= size or e == s):
                used += cost[e]
                e += 1
            spans.append((words[s][0], words[e - 1][1]))
            if e >= len(words):
                break
            back, nxt = 0, e
            while nxt - 1 > s and back + cost[nxt - 1] <= overlap:
                nxt -= 1
                back += cost[nxt]
            s = max(nxt, s + 1)
    return _make_chunks(doc, spans, "token")


def sentence_spans(text: str) -> list[Span]:
    return split_sentences(text)


def sliding_window(doc: Document, window: int = 5, stride: int = 3, size: int | None = None, **_: Any) -> list[Chunk]:
    """Windows of ``window`` sentences moving ``stride`` sentences at a time (overlap = window - stride)."""
    if window <= 0 or stride <= 0:
        raise ConfigError("window and stride must be > 0")
    sents = sentence_spans(doc.text)
    spans: list[Span] = []
    for s in range(0, len(sents), stride):
        grp = sents[s:s + window]
        spans.append((grp[0][0], grp[-1][1]))
        if s + window >= len(sents):
            break
    return _make_chunks(doc, spans, "sliding_window")


def semantic(doc: Document, size: int = 800, threshold: float | None = None, embedder: Any = None,
             percentile_cut: float = 25.0, min_size: int = 100, **_: Any) -> list[Chunk]:
    """Break between sentences where adjacent-sentence similarity drops (below a percentile or ``threshold``).

    Uses ``embedder`` (any ragkit Embedder) or the deterministic HashEmbedder.
    """
    from ..embeddings.base import HashEmbedder
    from ..textutil import cosine, percentile

    sents = sentence_spans(doc.text)
    if len(sents) <= 1:
        return _make_chunks(doc, sents or [(0, len(doc.text))], "semantic")
    emb = embedder or HashEmbedder()
    vecs = emb.embed([doc.text[s:e] for s, e in sents])
    sims = [cosine(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
    cut = threshold if threshold is not None else percentile(sims, percentile_cut)
    spans: list[Span] = []
    cur_s = sents[0][0]
    cur_e = sents[0][1]
    for i in range(1, len(sents)):
        s, e = sents[i]
        para_break = "\n\n" in doc.text[cur_e:s]
        breakpoint_here = (sims[i - 1] < cut or para_break) and cur_e - cur_s >= min_size
        if breakpoint_here or e - cur_s > size:
            spans.append((cur_s, cur_e))
            cur_s = s
        cur_e = e
    spans.append((cur_s, cur_e))
    return _make_chunks(doc, spans, "semantic")


def structure(doc: Document, size: int = 1000, overlap: int = 0, **_: Any) -> list[Chunk]:
    """One chunk per heading section (heading + body); oversized sections split recursively.

    Each chunk gets ``metadata["section"]`` (heading path joined with " > ").
    """
    from ..ingestion.parser import parse_structure

    secs = parse_structure(doc)
    groups: list[tuple[Span, list[str]]] = []
    cur: list[Any] = []
    for s in secs:
        if s.kind == "heading" and cur:
            groups.append(((cur[0].start, cur[-1].end), cur[0].heading_path))
            cur = []
        cur.append(s)
    if cur:
        groups.append(((cur[0].start, cur[-1].end), cur[0].heading_path))
    spans: list[Span] = []
    extra: list[dict[str, Any]] = []
    for (s, e), path in groups:
        sub = [(s, e)] if e - s <= size else _windows(_split_protected(doc.text, s, e, size, DEFAULT_SEPARATORS),
                                                     size, min(overlap, size - 1))
        for sp in sub:
            spans.append(sp)
            extra.append({"section": " > ".join(path)} if path else {})
    return _make_chunks(doc, spans, "structure", extra)


def markdown(doc: Document, size: int = 1000, overlap: int = 0, **_: Any) -> list[Chunk]:
    """Split on markdown headings (#..######); the heading path is kept in ``metadata["section"]``."""
    heads = [(m.start(), len(m.group(1)), m.group(2).strip()) for m in
             re.finditer(r"(?m)^(#{1,6})\s+(.+)$", doc.text)]
    if not heads:
        return [c.model_copy(update={"metadata": {**c.metadata, "strategy": "markdown"}})
                for c in recursive(doc, size=size, overlap=min(overlap, size - 1))]
    bounds = [h[0] for h in heads] + [len(doc.text)]
    spans: list[Span] = []
    extra: list[dict[str, Any]] = []
    if heads[0][0] > 0 and doc.text[:heads[0][0]].strip():
        spans.append((0, heads[0][0]))
        extra.append({})
    path: list[tuple[int, str]] = []
    for i, (pos, level, title) in enumerate(heads):
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        s, e = pos, bounds[i + 1]
        sect = " > ".join(t for _, t in path)
        if e - s <= size:
            spans.append((s, e))
            extra.append({"section": sect})
        else:
            for sp in _windows(_split_protected(doc.text, s, e, size, DEFAULT_SEPARATORS), size, min(overlap, size - 1)):
                spans.append(sp)
                extra.append({"section": sect})
    return _make_chunks(doc, spans, "markdown", extra)


def parent_child(doc: Document, size: int = 300, overlap: int = 30, parent_size: int | None = None,
                 **_: Any) -> list[Chunk]:
    """Small child chunks for precise retrieval, linked by ``parent_id`` to large parent chunks for context.

    Returns parents (``metadata["is_parent"]=True``, ids ``doc#pN``) followed by children.
    """
    _check(size, overlap)
    psize = parent_size or size * 4
    parents_spans = _windows(_split_recursive(doc.text, 0, len(doc.text), psize, DEFAULT_SEPARATORS), psize, 0)
    base = _base_meta(doc)
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for n, (ps, pe) in enumerate(parents_spans):
        if not doc.text[ps:pe].strip():
            continue
        pid = f"{doc.id}#p{n}"
        parents.append(Chunk(id=pid, doc_id=doc.id, text=doc.text[ps:pe].strip(), index=n, start=ps, end=pe,
                             metadata={**base, "strategy": "parent_child", "is_parent": True}))
        for s, e in _windows(_split_recursive(doc.text, ps, pe, size, DEFAULT_SEPARATORS), size, overlap):
            if not doc.text[s:e].strip():
                continue
            idx = len(children)
            children.append(Chunk(id=f"{doc.id}#{idx}", doc_id=doc.id, text=doc.text[s:e].strip(), index=idx,
                                  start=s, end=e, parent_id=pid,
                                  metadata={**base, "strategy": "parent_child", "is_parent": False}))
    return parents + children


_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


def table(doc: Document, size: int = 800, rows_per_chunk: int = 20, overlap: int = 0, **_: Any) -> list[Chunk]:
    """Tables split by row groups with the header row repeated in every chunk; other text split recursively.

    Because a repeated header is not contiguous in the source, table chunks carry
    the header in their text while ``start``/``end`` cover the rows.
    """
    lines = doc.text.split("\n")
    offs, pos = [], 0
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    chunks: list[Chunk] = []
    base = _base_meta(doc)
    i = 0
    text_start = 0

    def flush_text(s: int, e: int) -> None:
        if not doc.text[s:e].strip():
            return
        for ss, ee in _windows(_split_recursive(doc.text, s, e, size, DEFAULT_SEPARATORS), size, min(overlap, size - 1)):
            if doc.text[ss:ee].strip():
                idx = len(chunks)
                chunks.append(Chunk(id=f"{doc.id}#{idx}", doc_id=doc.id, text=doc.text[ss:ee].strip(), index=idx,
                                    start=ss, end=ee, metadata={**base, "strategy": "table", "content": "text"}))

    while i < len(lines):
        if _TABLE_LINE.match(lines[i]):
            j = i
            while j < len(lines) and _TABLE_LINE.match(lines[j]):
                j += 1
            flush_text(text_start, offs[i])
            header = [lines[i]]
            body_start = i + 1
            if body_start < j and re.fullmatch(r"\s*\|[\s:|-]+\|\s*", lines[body_start]):
                header.append(lines[body_start])
                body_start += 1
            rows = list(range(body_start, j))
            if not rows:
                rows = [i]
                header = []
            for g in range(0, len(rows), rows_per_chunk):
                grp = rows[g:g + rows_per_chunk]
                body = "\n".join(lines[r] for r in grp)
                text = "\n".join(header + [body]) if header else body
                s, e = offs[grp[0]], offs[grp[-1]] + len(lines[grp[-1]])
                idx = len(chunks)
                chunks.append(Chunk(id=f"{doc.id}#{idx}", doc_id=doc.id, text=text, index=idx, start=s, end=e,
                                    metadata={**base, "strategy": "table", "content": "table",
                                              "table_rows": len(grp)}))
            text_start = offs[j - 1] + len(lines[j - 1]) if j - 1 < len(lines) else len(doc.text)
            i = j
            continue
        i += 1
    flush_text(text_start, len(doc.text))
    return chunks


_CODE_BOUNDARY = re.compile(
    r"(?m)^(?:(?:async\s+)?def\s+\w+|class\s+\w+|(?:export\s+)?(?:async\s+)?function\s+\w+|"
    r"(?:public|private|protected|static|\s)*[\w<>\[\]]+\s+\w+\s*\([^)]*\)\s*\{|func\s+\w+|"
    r"(?:export\s+)?(?:const|let)\s+\w+\s*=\s*(?:async\s*)?\(|```)")


def code(doc: Document, size: int = 1500, overlap: int = 0, **_: Any) -> list[Chunk]:
    """Split source code at top-level definitions (def/class/function/func) or fenced blocks; oversized units by lines."""
    fences = [(m.start(), m.end()) for m in _FENCE.finditer(doc.text)]
    inside = lambda p: any(fs < p < fe for fs, fe in fences)  # noqa: E731
    bounds = {0, *[m.start() for m in _CODE_BOUNDARY.finditer(doc.text) if not inside(m.start())]}
    bounds.update(fe for _fs, fe in fences)
    starts = sorted(b for b in bounds if b < len(doc.text))
    units = [(starts[i], starts[i + 1] if i + 1 < len(starts) else len(doc.text)) for i in range(len(starts))]
    pieces: list[Span] = []
    for s, e in units:
        if e - s <= size:
            pieces.append((s, e))
        else:
            pieces.extend(_split_protected(doc.text, s, e, size, ["\n\n", "\n", " "]))
    spans = _windows(pieces, size, min(overlap, size - 1))
    extra = []
    for s, _e in spans:
        m = re.match(r"\s*(?:async\s+)?(?:def|class|function|func)\s+(\w+)", doc.text[s:])
        extra.append({"symbol": m.group(1)} if m else {})
    return _make_chunks(doc, spans, "code", extra)


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": fixed,
    "recursive": recursive,
    "token": token,
    "semantic": semantic,
    "structure": structure,
    "markdown": markdown,
    "parent_child": parent_child,
    "sliding_window": sliding_window,
    "table": table,
    "code": code,
}

DESCRIPTIONS: dict[str, str] = {name: (fn.__doc__ or "").strip().splitlines()[0] for name, fn in STRATEGIES.items()}


def chunk_document(doc: Document, strategy: str = "recursive", **opts: Any) -> list[Chunk]:
    """Chunk ``doc`` with a named strategy. Unknown option keys are ignored by each strategy."""
    fn = STRATEGIES.get(strategy.replace("-", "_"))
    if fn is None:
        raise ConfigError(f"unknown chunking strategy '{strategy}'. Choose from: {', '.join(STRATEGIES)}")
    chunks = fn(doc, **opts)
    for c in chunks:
        c.metadata.setdefault("token_count", count_tokens(c.text))
    return chunks


def chunk_documents(docs: list[Document], strategy: str = "recursive", **opts: Any) -> list[Chunk]:
    """Chunk many documents."""
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, strategy, **opts))
    return out
