"""Grounded answer generation shared by the pipeline, graph RAG and the agentic workflow.

``generate_answer`` packs hits into a ``[chunk_id]``-tagged context, asks the LLM,
keeps only citations that point at chunks in the context, and fills usage/cost.
"""
from __future__ import annotations

import time
from typing import Any, Iterator

from .llm.base import IDK, LLM
from .models import Answer, Citation, SearchHit
from .prompts import RAG_ANSWER_PROMPT, RAG_SYSTEM_PROMPT, extract_citations, render
from .retrieval.context import ContextBundle, build_context, compress

# USD per 1K tokens [input, output]; override with GenerationConfig.prices.
DEFAULT_PRICES: dict[str, list[float]] = {
    "mock": [0.0, 0.0],
    "gpt-4o-mini": [0.00015, 0.0006],
    "gpt-4o": [0.0025, 0.01],
    "claude-opus-5-5": [0.005, 0.025],
}


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             prices: dict[str, list[float]] | None = None) -> float:
    """Cost of one call from a per-1K-token price table (unknown model -> 0.0)."""
    table = {**DEFAULT_PRICES, **(prices or {})}
    key = model if model in table else model.split("/")[-1]
    p = table.get(key)
    if not p:
        return 0.0
    return round(input_tokens / 1000 * p[0] + output_tokens / 1000 * (p[1] if len(p) > 1 else p[0]), 8)


def make_prompt(question: str, bundle: ContextBundle) -> str:
    """The user prompt: tagged context + question (see :data:`ragkit.prompts.RAG_ANSWER_PROMPT`)."""
    return render(RAG_ANSWER_PROMPT, context=bundle.text or "(no context)", question=question)


def prepare_context(question: str, hits: list[SearchHit], max_context_tokens: int = 3000,
                    use_compress: bool = False) -> tuple[ContextBundle, list[SearchHit]]:
    """Build the context bundle and return it with the hits that made it in."""
    if use_compress:
        hits = compress(hits, question)
    bundle = build_context(hits, max_tokens=max_context_tokens)
    keep = set(bundle.chunk_ids)
    return bundle, [h for h in hits if h.chunk.id in keep]


def citations_for(text: str, hits: list[SearchHit]) -> list[Citation]:
    """Citations in ``text`` that refer to chunks among ``hits`` (others are dropped as invalid)."""
    by_id = {h.chunk.id: h for h in hits}
    out: list[Citation] = []
    for cid in extract_citations(text):
        h = by_id.get(cid)
        if h is None:
            continue
        src = str(h.chunk.metadata.get("source") or h.chunk.doc_id)
        out.append(Citation(chunk_id=cid, source=src, quote=h.chunk.text[:200]))
    return out


def finish_answer(question: str, text: str, used: list[SearchHit], *, model: str, input_tokens: int,
                  output_tokens: int, started: float, prices: dict[str, list[float]] | None = None,
                  flags: list[str] | None = None) -> Answer:
    """Assemble an :class:`Answer` (citations validated against ``used``; none for an "I don't know")."""
    cits = [] if IDK in text else citations_for(text, used)
    flags = list(flags or [])
    if IDK in text:
        flags.append("no_answer")
    elif not cits:
        flags.append("uncited")
    usage = {"input_tokens": float(input_tokens), "output_tokens": float(output_tokens),
             "cost_usd": cost_usd(model, input_tokens, output_tokens, prices)}
    return Answer(question=question, answer=text.strip(), citations=cits, hits=used, usage=usage,
                  latency_ms=round((time.perf_counter() - started) * 1000, 3), flags=flags)


def generate_answer(question: str, hits: list[SearchHit], llm: LLM, *, max_context_tokens: int = 3000,
                    max_tokens: int = 512, system: str | None = None, use_compress: bool = False,
                    prices: dict[str, list[float]] | None = None, started: float | None = None,
                    flags: list[str] | None = None) -> Answer:
    """Answer ``question`` from ``hits`` with ``llm``; "I don't know" when nothing was retrieved."""
    t0 = started if started is not None else time.perf_counter()
    bundle, used = prepare_context(question, hits, max_context_tokens, use_compress)
    model = getattr(llm, "model", None) or getattr(llm, "name", "llm")
    if not used:
        return finish_answer(question, IDK, [], model=model, input_tokens=0, output_tokens=0, started=t0,
                             prices=prices, flags=flags)
    res = llm.complete(make_prompt(question, bundle), system=system or RAG_SYSTEM_PROMPT, max_tokens=max_tokens)
    return finish_answer(question, res.text, used, model=res.model or model, input_tokens=res.input_tokens,
                         output_tokens=res.output_tokens, started=t0, prices=prices, flags=flags)


def stream_answer(question: str, hits: list[SearchHit], llm: LLM, *, max_context_tokens: int = 3000,
                  max_tokens: int = 512, system: str | None = None, use_compress: bool = False,
                  prices: dict[str, list[float]] | None = None, started: float | None = None,
                  flags: list[str] | None = None) -> Iterator[Any]:
    """Yield answer text pieces (``str``), then the final :class:`Answer` object."""
    from .tokens import count_tokens

    t0 = started if started is not None else time.perf_counter()
    bundle, used = prepare_context(question, hits, max_context_tokens, use_compress)
    model = getattr(llm, "model", None) or getattr(llm, "name", "llm")
    if not used:
        yield IDK
        yield finish_answer(question, IDK, [], model=model, input_tokens=0, output_tokens=0, started=t0,
                            prices=prices, flags=flags)
        return
    prompt = make_prompt(question, bundle)
    sys_prompt = system or RAG_SYSTEM_PROMPT
    parts: list[str] = []
    for piece in llm.stream(prompt, system=sys_prompt, max_tokens=max_tokens):
        parts.append(piece)
        yield piece
    text = "".join(parts)
    yield finish_answer(question, text, used, model=model, input_tokens=count_tokens(sys_prompt + prompt),
                        output_tokens=count_tokens(text), started=t0, prices=prices, flags=flags)
