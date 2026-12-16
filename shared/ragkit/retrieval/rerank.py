"""Rerankers: lexical (default, no deps), cross-encoder (sentence-transformers), LLM-as-reranker."""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any

from .. import prompts
from .._optional import require
from ..models import SearchHit
from ..textutil import tokenize


def _reorder(hits: list[SearchHit], scores: list[float], top_k: int | None) -> list[SearchHit]:
    pairs = sorted(zip(scores, range(len(hits))), key=lambda x: (-x[0], x[1]))
    out = []
    for r, (s, i) in enumerate(pairs[: top_k or len(hits)]):
        h = hits[i].model_copy()
        h.chunk = h.chunk.model_copy(update={"metadata": {**h.chunk.metadata, "first_stage_score": hits[i].score,
                                                          "first_stage_rank": hits[i].rank}})
        h.score, h.rank = float(s), r
        out.append(h)
    return out


class Reranker(ABC):
    """Reorder candidate hits for a query; returns at most ``top_k`` hits with new scores and ranks."""

    name = "reranker"

    @abstractmethod
    def rerank(self, query: str, hits: list[SearchHit], top_k: int | None = None) -> list[SearchHit]:
        ...


class LexicalReranker(Reranker):
    """IDF-weighted query-term coverage + phrase bonus + a little of the first-stage score.

    Cheap and dependency-free; a useful baseline and offline default.
    """

    name = "lexical"

    def __init__(self, first_stage_weight: float = 0.2) -> None:
        self.w = first_stage_weight

    def rerank(self, query: str, hits: list[SearchHit], top_k: int | None = None) -> list[SearchHit]:
        if not hits:
            return []
        q = tokenize(query)
        qs = set(q)
        docs = [set(tokenize(h.chunk.text)) for h in hits]
        n = len(hits)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(1 for d in docs if t in d))) for t in qs}
        total = sum(idf.values()) or 1.0
        fs = [h.score for h in hits]
        lo, hi = min(fs), max(fs)
        bigrams = [f"{a} {b}" for a, b in zip(q, q[1:])]
        scores = []
        for h, d in zip(hits, docs):
            cov = sum(idf[t] for t in qs if t in d) / total
            text = " ".join(tokenize(h.chunk.text))
            phrase = sum(1 for bg in bigrams if bg in text) / len(bigrams) if bigrams else 0.0
            first = (h.score - lo) / (hi - lo) if hi > lo else 1.0
            scores.append((1 - self.w) * (0.8 * cov + 0.2 * phrase) + self.w * first)
        return _reorder(hits, scores, top_k)


class CrossEncoderReranker(Reranker):
    """sentence-transformers CrossEncoder, e.g. ``cross-encoder/ms-marco-MiniLM-L-6-v2`` or ``BAAI/bge-reranker-base``."""

    name = "cross-encoder"

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 32,
                 device: str | None = None) -> None:
        st = require("sentence_transformers", "sentence-transformers", "cross-encoder reranking")
        self.model = st.CrossEncoder(model, device=device)
        self.batch_size = batch_size

    def rerank(self, query: str, hits: list[SearchHit], top_k: int | None = None) -> list[SearchHit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits], batch_size=self.batch_size,
                                    show_progress_bar=False)
        return _reorder(hits, [float(s) for s in scores], top_k)


class LLMReranker(Reranker):
    """Listwise LLM scoring (0-10 per passage). Falls back to lexical with the mock LLM or unparsable output."""

    name = "llm"

    def __init__(self, llm: Any, max_chars: int = 600) -> None:
        self.llm = llm
        self.max_chars = max_chars
        self.fallback = LexicalReranker()

    def rerank(self, query: str, hits: list[SearchHit], top_k: int | None = None) -> list[SearchHit]:
        if not hits:
            return []
        if self.llm is None or getattr(self.llm, "is_mock", False):
            return self.fallback.rerank(query, hits, top_k)
        passages = "\n\n".join(f"{i + 1}. {h.chunk.text[: self.max_chars]}" for i, h in enumerate(hits))
        text = self.llm.complete(prompts.render(prompts.RERANK_PROMPT, question=query, passages=passages),
                                 max_tokens=10 * len(hits) + 20).text
        scores = [0.0] * len(hits)
        found = 0
        for m in re.finditer(r"(?m)^\s*(\d+)\s*[:.)-]\s*(\d+(?:\.\d+)?)", text):
            i = int(m.group(1)) - 1
            if 0 <= i < len(hits):
                scores[i] = float(m.group(2))
                found += 1
        if not found:
            return self.fallback.rerank(query, hits, top_k)
        return _reorder(hits, [s + 1e-3 * (len(hits) - i) for i, s in enumerate(scores)], top_k)


def get_reranker(name: str = "lexical", llm: Any = None, model: str | None = None) -> Reranker | None:
    """'none' -> None, 'lexical', 'cross-encoder', 'llm'."""
    if name in (None, "none", ""):
        return None
    if name == "lexical":
        return LexicalReranker()
    if name == "cross-encoder":
        return CrossEncoderReranker(model) if model else CrossEncoderReranker()
    if name == "llm":
        return LLMReranker(llm)
    raise ValueError(f"unknown reranker '{name}' (none, lexical, cross-encoder, llm)")
