"""BM25 (Okapi) sparse retrieval over chunks, stdlib only.

Filters are applied before scoring, with the same semantics as the vector stores,
so sparse retrieval can never surface a chunk the dense side would have excluded.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter

from ..models import Chunk, SearchHit
from ..textutil import tokenize
from ..vectorstores.base import Filter, matches_filter, validate_filter


class BM25Index:
    """In-memory BM25 index. ``k1`` controls term-frequency saturation, ``b`` length normalisation."""

    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: dict[str, Chunk] = {}
        self.tf: dict[str, Counter[str]] = {}
        self.len: dict[str, int] = {}
        self.df: Counter[str] = Counter()
        self.postings: dict[str, set[str]] = {}
        if chunks:
            self.add(chunks)

    def add(self, chunks: list[Chunk]) -> None:
        """Add or replace chunks."""
        for c in chunks:
            if c.id in self.chunks:
                self.remove([c.id])
            toks = tokenize(c.text)
            tf = Counter(toks)
            self.chunks[c.id] = c
            self.tf[c.id] = tf
            self.len[c.id] = len(toks)
            for t in tf:
                self.df[t] += 1
                self.postings.setdefault(t, set()).add(c.id)

    def remove(self, ids: list[str]) -> int:
        """Remove chunks by id."""
        n = 0
        for cid in ids:
            tf = self.tf.pop(cid, None)
            if tf is None:
                continue
            for t in tf:
                self.df[t] -= 1
                self.postings[t].discard(cid)
                if self.df[t] <= 0:
                    del self.df[t]
                    self.postings.pop(t, None)
            self.chunks.pop(cid, None)
            self.len.pop(cid, None)
            n += 1
        return n

    def __len__(self) -> int:
        return len(self.chunks)

    def idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5, filter: Filter | None = None) -> list[SearchHit]:  # noqa: A002
        """Top-k chunks by BM25 score among those matching ``filter``."""
        flt = validate_filter(filter)
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        avgdl = sum(self.len.values()) / len(self.len) or 1.0
        cands: set[str] = set()
        for t in set(terms):
            cands |= self.postings.get(t, set())
        scores = []
        qtf = Counter(terms)
        for cid in cands:
            if flt and not matches_filter(self.chunks[cid].metadata, flt):
                continue
            tf, dl = self.tf[cid], self.len[cid]
            s = 0.0
            for t, qn in qtf.items():
                f = tf.get(t, 0)
                if f:
                    s += qn * self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            if s > 0:
                scores.append((s, cid))
        top = heapq.nlargest(k, scores)
        return [SearchHit(chunk=self.chunks[cid], score=s, retriever="bm25", rank=r) for r, (s, cid) in enumerate(top)]
