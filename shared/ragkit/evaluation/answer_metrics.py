"""Answer-quality metrics: faithfulness, relevancy, context precision/recall, citations, hallucinations.

Heuristic versions are deterministic and dependency-free (content-word overlap
with light stemming, plus exact matching of numbers and proper names). Pass
``judge=`` any :class:`ragkit.llm.base.LLM` to use an LLM judge instead where
supported; a mock judge falls back to the heuristic.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from ..prompts import CITATION_RE, JUDGE_FAITHFULNESS_PROMPT, extract_citations, render
from ..textutil import split_sentences, tokenize

SUPPORT_THRESHOLD = 0.6
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_PROPER = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+(?:[A-Z][a-z]+)*\b")
_IDK = "i don't know"


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "ly"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _terms(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(CITATION_RE.sub(" ", text))}


def _claims(answer: str) -> list[str]:
    text = CITATION_RE.sub("", answer)
    out = []
    for s, e in split_sentences(text):
        c = text[s:e].strip(" .;")
        if len(tokenize(c)) >= 2 and _IDK not in c.lower():
            out.append(c)
    return out


def _use_judge(judge: Any) -> bool:
    return judge is not None and not getattr(judge, "is_mock", False)


def claim_support(claim: str, contexts: Sequence[str]) -> float:
    """How well ``contexts`` support ``claim`` (0-1): term coverage, zeroed by unseen numbers or names."""
    ctx = " \n".join(contexts)
    ctx_terms = _terms(ctx)
    terms = _terms(claim)
    if not terms:
        return 1.0
    cov = len(terms & ctx_terms) / len(terms)
    nums = set(_NUM.findall(claim))
    if nums - set(_NUM.findall(ctx)):
        cov = min(cov, 0.3)
    names = {n.lower() for n in _PROPER.findall(claim)}
    if names and names - {t.lower() for t in re.findall(r"[A-Za-z]+", ctx)}:
        cov = min(cov, 0.4)
    return cov


def detect_hallucinations(answer: str, contexts: Sequence[str], judge: Any = None,
                          threshold: float = SUPPORT_THRESHOLD) -> list[str]:
    """Claims (sentences) of ``answer`` not supported by ``contexts``; ``[]`` when all are grounded."""
    if _use_judge(judge):
        text = judge.complete(render(JUDGE_FAITHFULNESS_PROMPT, context="\n\n".join(contexts),
                                     answer=answer)).text.strip()
        if "ALL SUPPORTED" in text.upper():
            return []
        return [ln.strip("-* ").strip() for ln in text.splitlines() if ln.strip()]
    return [c for c in _claims(answer) if claim_support(c, contexts) < threshold]


def faithfulness(answer: str, contexts: Sequence[str], judge: Any = None) -> float:
    """Share of the answer's claims supported by the contexts (1.0 for an abstention or empty answer)."""
    claims = _claims(answer)
    if not claims:
        return 1.0
    bad = detect_hallucinations(answer, contexts, judge=judge)
    return max(0.0, 1.0 - len(bad) / len(claims))


def answer_relevancy(question: str, answer: str) -> float:
    """How much of the question's content the answer addresses (0 for "I don't know")."""
    if _IDK in answer.lower():
        return 0.0
    q, a = _terms(question), _terms(answer)
    if not q:
        return 0.0
    return len(q & a) / len(q)


def _relevant(ctx: str, ref_terms: set[str], min_overlap: float) -> bool:
    if not ref_terms:
        return False
    return len(ref_terms & _terms(ctx)) / len(ref_terms) >= min_overlap


def context_precision(question: str, contexts: Sequence[str], ground_truth: str | None = None,
                      min_overlap: float = 0.3) -> float:
    """Ranking-aware precision of the contexts: mean precision@i at each relevant position.

    A context counts as relevant when it covers ``min_overlap`` of the ground truth's
    terms (or the question's, when no ground truth is given).
    """
    ref = _terms(ground_truth or question)
    hits, total = 0, 0.0
    for i, c in enumerate(contexts, 1):
        if _relevant(c, ref, min_overlap):
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def context_recall(ground_truth: str, contexts: Sequence[str]) -> float:
    """Share of the ground truth's content the contexts contain (mean term coverage over its sentences)."""
    ctx_terms = _terms(" \n".join(contexts))
    parts = [ground_truth[s:e] for s, e in split_sentences(ground_truth)] or [ground_truth]
    scores = []
    for p in parts:
        t = _terms(p)
        if t:
            scores.append(len(t & ctx_terms) / len(t))
    return sum(scores) / len(scores) if scores else 0.0


def citation_correctness(answer: str, valid_ids: Iterable[str], gold_ids: Iterable[str] | None = None
                         ) -> dict[str, Any]:
    """Score the ``[chunk_id]`` citations of an answer.

    ``valid_rate``: cited ids that exist in the retrieved context; with ``gold_ids``,
    ``precision``/``recall`` against the gold chunks and ``score`` their F1; without,
    ``score`` is ``valid_rate``. No citations scores 0.
    """
    cited = extract_citations(answer)
    valid = set(valid_ids)
    gold = set(gold_ids or [])
    out: dict[str, Any] = {"score": 0.0, "valid_rate": 0.0, "precision": 0.0, "recall": 0.0,
                           "cited": cited, "invalid": [c for c in cited if c not in valid]}
    if not cited:
        return out
    out["valid_rate"] = sum(1 for c in cited if c in valid) / len(cited)
    if gold:
        tp = sum(1 for c in cited if c in gold)
        p, r = tp / len(cited), tp / len(gold)
        out.update(precision=p, recall=r, score=(2 * p * r / (p + r)) if p + r else 0.0)
    else:
        out.update(precision=out["valid_rate"], score=out["valid_rate"])
    return out


def answer_correctness(answer: str, ground_truth: str) -> float:
    """Token F1 between answer and ground truth (citations removed); a cheap exact-answer proxy."""
    a, g = _terms(answer), _terms(ground_truth)
    if not a or not g:
        return 0.0
    tp = len(a & g)
    if not tp:
        return 0.0
    p, r = tp / len(a), tp / len(g)
    return 2 * p * r / (p + r)
