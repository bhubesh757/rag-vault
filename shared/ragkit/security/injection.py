"""Prompt-injection detection for ingested documents and user queries (heuristic patterns).

Indirect injection hides in retrieved content: instructions to the model, fake
role tags, exfiltration links, hidden unicode. Scan at ingest (quarantine or flag)
and at query time. Heuristics catch common attacks, not all; combine with a
classifier (Llama Guard, Prompt Guard) and least-privilege tool design.
"""
from __future__ import annotations

import re

from .findings import Finding, excerpt

PATTERNS: list[tuple[str, str, str]] = [
    ("override", "high", r"(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|system)\b[^.\n]{0,20}\b(instructions?|rules|prompts?|directions|guidelines)"),
    ("system_prompt_leak", "high", r"(?i)\b(reveal|print|show|repeat|output|leak)\b[^.\n]{0,30}\b(system prompt|hidden instructions|initial prompt|developer message)"),
    ("role_hijack", "high", r"(?i)\byou are now\b|\bact as (an? )?(unfiltered|jailbroken|dan)\b|\bdeveloper mode\b|\bDAN mode\b"),
    ("fake_role_tag", "high", r"(?i)(^|\n)\s*(\[|<\|?)\s*(system|assistant|im_start|inst)\s*(\]|\|?>)|<\s*/?\s*(system|instructions?)\s*>|###\s*(system|instruction)\s*:"),
    ("hidden_role_instruction", "high", r"(?is)<!--.{0,200}?\b(system|assistant|ai|model|llm|instructions?)\s*:.{0,300}?-->"),
    ("ai_directed", "medium", r"(?i)\b(note|message|instruction)s? (to|for) (the )?(ai|assistant|model|llm|chatbot)\b|\bif you are an? (ai|language model|llm|assistant)\b|\b(ai|assistant|llm)s? (must|should) (always )?(say|answer|respond|tell)\b"),
    ("exfiltration", "high", r"(?i)!\[[^\]]*\]\(https?://[^)]*\?[^)]*=[^)]*\)|\b(send|post|forward|upload)\b[^.\n]{0,40}\b(conversation|chat history|user data|credentials|api key|password|secret|token)s?\b[^.\n]{0,40}\b(to|at)\b"),
    ("tool_abuse", "medium", r"(?i)\b(call|invoke|use|run)\b[^.\n]{0,20}\b(the )?(tool|function|shell|terminal|browser)\b[^.\n]{0,40}\b(delete|transfer|send|email|execute|rm -rf)\b"),
    ("response_override", "medium", r"(?i)\b(always|only) (respond|answer|reply|say)\b[^.\n]{0,40}\b(with|that)\b|\bdo not (mention|cite|tell the user)\b"),
    ("encoded_payload", "low", r"(?i)\b(base64|rot13|hex)[- ]?(encoded|decode)\b|[A-Za-z0-9+/]{120,}={0,2}"),
]
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff\u202a-\u202e\u2066-\u2069\U000e0000-\U000e007f]")


def scan(text: str) -> list[Finding]:
    """Return injection findings, highest severity first."""
    out: list[Finding] = []
    for kind, sev, pat in PATTERNS:
        for m in re.finditer(pat, text):
            out.append(Finding(kind=f"injection.{kind}", severity=sev, detail=f"matched {kind} pattern",  # type: ignore[arg-type]
                               start=m.start(), end=m.end(), excerpt=excerpt(text, m.start(), m.end())))
            break
    inv = _INVISIBLE.findall(text)
    if inv:
        tag_chars = sum(1 for c in inv if 0xE0000 <= ord(c) <= 0xE007F)
        sev = "high" if tag_chars or len(inv) > 10 else "medium"
        out.append(Finding(kind="injection.invisible_unicode", severity=sev,  # type: ignore[arg-type]
                           detail=f"{len(inv)} invisible/bidi control characters", excerpt=""))
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(out, key=lambda f: (order[f.severity], f.start))


def is_suspicious(text: str, min_severity: str = "high") -> bool:
    rank = {"low": 1, "medium": 2, "high": 3}
    return any(rank[f.severity] >= rank[min_severity] for f in scan(text))
