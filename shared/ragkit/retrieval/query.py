"""Query transformation: conversational rewrite, multi-query expansion, decomposition, HyDE.

Each function uses an LLM when one is given (and is not the mock) and otherwise a
deterministic heuristic, so pipelines and tests work offline.
"""
from __future__ import annotations

import re
from typing import Any

from .. import prompts
from ..textutil import STOPWORDS, tokenize

_FILLER = re.compile(r"(?i)^\s*(hey|hi|hello)?[,!\s]*(can|could|would) you (please )?(tell me|explain|let me know)\s*|"
                     r"^\s*(please|kindly)\s+|^\s*i (want|need|would like) to know\s*")
_PRONOUN = re.compile(r"(?i)\b(it|its|they|them|their|this|that|these|those|he|she|his|her)\b")
_ENTITY = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:[ -][A-Z0-9][a-zA-Z0-9]*)*)\b")

SYNONYMS = {
    "refund": ["return", "money back"], "return": ["refund"], "price": ["cost", "list price"],
    "cost": ["price"], "fee": ["charge"], "policy": ["rules", "terms"], "error": ["failure", "issue"],
    "outage": ["incident", "offline"], "battery": ["charge"], "warranty": ["guarantee"],
    "ceo": ["chief executive"], "reset": ["restart", "reboot"], "delete": ["remove"], "password": ["credential"],
}


def _use_llm(llm: Any) -> bool:
    return llm is not None and not getattr(llm, "is_mock", False)


def _history_text(history: list[Any] | None) -> str:
    lines = []
    for turn in history or []:
        if isinstance(turn, dict):
            lines.append(f"{turn.get('role', 'user')}: {turn.get('content', '')}")
        else:
            lines.append(str(turn))
    return "\n".join(lines)


def _last_entity(history: list[Any] | None) -> str | None:
    for turn in reversed(history or []):
        text = turn.get("content", "") if isinstance(turn, dict) else str(turn)
        ents = [e for e in _ENTITY.findall(text) if e.lower() not in STOPWORDS and len(e) > 2
                and e not in ("What", "How", "Who", "When", "Where", "Which", "Why", "The", "Is", "Can", "Does")]
        if ents:
            return ents[-1]
    return None


def rewrite(query: str, history: list[Any] | None = None, llm: Any = None) -> str:
    """Standalone search query: strip filler and resolve pronouns from the conversation."""
    if _use_llm(llm):
        out = llm.complete(prompts.render(prompts.QUERY_REWRITE_PROMPT, history=_history_text(history) or "(none)",
                                          question=query)).text.strip()
        return out.splitlines()[0].strip().strip('"') if out else query
    q = _FILLER.sub("", query).strip()
    q = q[0].upper() + q[1:] if q else query
    ent = _last_entity(history)
    if ent and _PRONOUN.search(q) and ent.lower() not in q.lower():
        q = _PRONOUN.sub(lambda m: ent + ("'s" if m.group(1).lower() in ("its", "their", "his", "her") else ""), q,
                         count=1)
    return q


def multi_query(query: str, n: int = 3, llm: Any = None) -> list[str]:
    """``n`` query variants (original first) for multi-query retrieval."""
    out = [query]
    if _use_llm(llm):
        text = llm.complete(prompts.render(prompts.MULTI_QUERY_PROMPT, n=n, question=query)).text
        out += [re.sub(r"^\s*(\d+[.)]|-)\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
    else:
        terms = tokenize(query, stop=True)
        if terms:
            out.append(" ".join(terms))
        expanded = []
        for t in terms:
            expanded.append(t)
            expanded += SYNONYMS.get(t, [])[:1]
        if expanded and expanded != terms:
            out.append(" ".join(expanded))
        if len(terms) > 2:
            out.append(" ".join(sorted(terms, key=len, reverse=True)[:3]))
    seen, uniq = set(), []
    for q in out:
        key = q.lower().strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(q)
    return uniq[:max(1, n)]


def decompose(query: str, llm: Any = None) -> list[str]:
    """Split a compound question into simple sub-questions."""
    if _use_llm(llm):
        text = llm.complete(prompts.render(prompts.DECOMPOSE_PROMPT, question=query)).text
        subs = [re.sub(r"^\s*(\d+[.)]|-)\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
        return subs or [query]
    q = query.strip()
    m = re.match(r"(?i)^(compare|what is the difference between)\s+(.+?)\s+(and|vs\.?|versus)\s+(.+?)\??$", q)
    if m:
        return [f"What is {m.group(2)}?", f"What is {m.group(4)}?"]
    m = re.match(r"(?i)^(.+?)\s+(vs\.?|versus)\s+(.+?)\??$", q)
    if m:
        return [f"What is {m.group(1)}?", f"What is {m.group(3)}?"]
    parts = [p.strip(" ,;") for p in re.split(r"\?\s+|;\s+|,?\s+and\s+(?=(?:what|how|who|when|where|which|why|is|are|does|do|can)\b)",
                                             q, flags=re.I) if p and p.strip(" ,;")]
    if len(parts) <= 1:
        return [q]
    return [p if p.endswith("?") else p + "?" for p in parts]


def hyde(query: str, llm: Any = None) -> str:
    """Hypothetical document for HyDE: embed this instead of (or with) the query."""
    if _use_llm(llm):
        return llm.complete(prompts.render(prompts.HYDE_PROMPT, question=query), max_tokens=200).text.strip()
    terms = tokenize(query)
    expanded = []
    for t in terms:
        expanded += [t] + SYNONYMS.get(t, [])
    topic = " ".join(terms) or query
    return (f"{query.rstrip('?')}. This section describes {topic}. "
            f"Key terms: {', '.join(dict.fromkeys(expanded))}.")
