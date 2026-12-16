"""Hybrid retrieval: fuse dense and sparse result lists with RRF or weighted score fusion."""
from __future__ import annotations

from typing import Any, Sequence

from ..models import SearchHit
from ..vectorstores.base import Filter


def reciprocal_rank_fusion(result_lists: Sequence[list[SearchHit]], k: int = 60,
                           weights: Sequence[float] | None = None) -> list[SearchHit]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)). Scale-free, robust default."""
    scores: dict[str, float] = {}
    best: dict[str, SearchHit] = {}
    sources: dict[str, list[str]] = {}
    for li, hits in enumerate(result_lists):
        w = weights[li] if weights else 1.0
        for rank, h in enumerate(hits):
            cid = h.chunk.id
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank + 1)
            best.setdefault(cid, h)
            sources.setdefault(cid, []).append(h.retriever)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for r, (cid, s) in enumerate(fused):
        h = best[cid].model_copy()
        h.score, h.rank, h.retriever = s, r, "hybrid"
        h.chunk = h.chunk.model_copy(update={"metadata": {**h.chunk.metadata, "found_by": sorted(set(sources[cid]))}})
        out.append(h)
    return out


def weighted_fusion(lists: Sequence[list[SearchHit]], weights: Sequence[float] | None = None) -> list[SearchHit]:
    """Min-max normalise each list's scores to [0, 1] and sum with ``weights``."""
    weights = list(weights or [1.0 / len(lists)] * len(lists))
    if len(weights) != len(lists):
        raise ValueError("weights must match the number of result lists")
    scores: dict[str, float] = {}
    best: dict[str, SearchHit] = {}
    for w, hits in zip(weights, lists):
        if not hits:
            continue
        vals = [h.score for h in hits]
        lo, hi = min(vals), max(vals)
        for h in hits:
            norm = (h.score - lo) / (hi - lo) if hi > lo else 1.0
            scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + w * norm
            best.setdefault(h.chunk.id, h)
    out = []
    for r, (cid, s) in enumerate(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))):
        h = best[cid].model_copy()
        h.score, h.rank, h.retriever = s, r, "hybrid"
        out.append(h)
    return out


class HybridRetriever:
    """Run a dense and a sparse retriever with the same filter and fuse the results."""

    def __init__(self, dense: Any, sparse: Any, mode: str = "rrf", weights: Sequence[float] = (0.5, 0.5),
                 candidates: int = 20, rrf_k: int = 60) -> None:
        if mode not in ("rrf", "weighted"):
            raise ValueError("mode must be 'rrf' or 'weighted'")
        self.dense, self.sparse = dense, sparse
        self.mode, self.weights, self.candidates, self.rrf_k = mode, list(weights), candidates, rrf_k

    def search(self, query: str, k: int = 5, filter: Filter | None = None) -> list[SearchHit]:  # noqa: A002
        n = max(k, self.candidates)
        d = self.dense.search(query, k=n, filter=filter)
        s = self.sparse.search(query, k=n, filter=filter)
        fused = reciprocal_rank_fusion([d, s], k=self.rrf_k, weights=self.weights) if self.mode == "rrf" \
            else weighted_fusion([d, s], self.weights)
        return fused[:k]
