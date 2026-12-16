"""Finding model shared by the security scanners."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Severity = Literal["low", "medium", "high"]
SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3}


class Finding(BaseModel):
    """One security finding in a piece of text."""

    kind: str
    severity: Severity
    detail: str
    start: int = -1
    end: int = -1
    excerpt: str = ""


def max_severity(findings: list[Finding]) -> str | None:
    if not findings:
        return None
    return max(findings, key=lambda f: SEVERITY_ORDER[f.severity]).severity


def excerpt(text: str, s: int, e: int, width: int = 40) -> str:
    a, b = max(0, s - width), min(len(text), e + width)
    return ("…" if a else "") + " ".join(text[a:b].split()) + ("…" if b < len(text) else "")
