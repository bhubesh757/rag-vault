"""Ranking metrics for retrieval (binary relevance): recall, precision, MRR, nDCG, hit rate.

``retrieved`` is the ranked list of ids (chunk ids or source names); ``relevant``
is the set of gold ids. Every function is defined for empty inputs (returns 0.0).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from ..models import RetrievalReport


def _dedupe(retrieved: Sequence[str]) -> list[str]:
    """Keep the first occurrence of each id (several chunks of one source count once)."""
    return list(dict.fromkeys(retrieved))


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant ids found in the top ``k``."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    return len(set(_dedupe(retrieved)[:k]) & rel) / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top ``k`` that is relevant (divides by ``k``, the standard definition)."""
    rel = set(relevant)
    if k <= 0 or not retrieved:
        return 0.0
    return sum(1 for r in _dedupe(retrieved)[:k] if r in rel) / k


def mrr(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first relevant id (0 when none is retrieved)."""
    rel = set(relevant)
    for i, r in enumerate(_dedupe(retrieved), 1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary gains."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(_dedupe(retrieved)[:k]) if r in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg else 0.0


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant id is in the top ``k``, else 0.0."""
    rel = set(relevant)
    return 1.0 if set(_dedupe(retrieved)[:k]) & rel else 0.0


def retrieval_scores(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> dict[str, float]:
    """All metrics for one ranked list, keyed ``recall@k``, ``precision@k``, ``mrr``, ``ndcg@k``, ``hit_rate@k``."""
    rel = list(relevant)
    return {f"recall@{k}": recall_at_k(retrieved, rel, k), f"precision@{k}": precision_at_k(retrieved, rel, k),
            "mrr": mrr(retrieved, rel), f"ndcg@{k}": ndcg_at_k(retrieved, rel, k),
            f"hit_rate@{k}": hit_rate_at_k(retrieved, rel, k)}


def evaluate_retrieval(cases: Iterable[dict[str, Any]], k: int = 5) -> RetrievalReport:
    """Mean metrics over cases of ``{"retrieved": [...], "relevant": [...]}`` (extra keys are kept per case)."""
    per: list[dict[str, Any]] = []
    for c in cases:
        retrieved, relevant = list(c.get("retrieved") or []), list(c.get("relevant") or [])
        per.append({**{k_: v for k_, v in c.items() if k_ not in ("retrieved", "relevant")},
                    "recall": recall_at_k(retrieved, relevant, k), "precision": precision_at_k(retrieved, relevant, k),
                    "mrr": mrr(retrieved, relevant), "ndcg": ndcg_at_k(retrieved, relevant, k),
                    "hit_rate": hit_rate_at_k(retrieved, relevant, k)})
    n = len(per)
    mean = (lambda key: sum(p[key] for p in per) / n) if n else (lambda key: 0.0)
    return RetrievalReport(k=k, n=n, recall=mean("recall"), precision=mean("precision"), mrr=mean("mrr"),
                           ndcg=mean("ndcg"), hit_rate=mean("hit_rate"), per_case=per)
