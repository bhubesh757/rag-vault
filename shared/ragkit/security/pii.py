"""PII detection and redaction (regex + checksum validation; plug in Presidio for production NER)."""
from __future__ import annotations

import re

from .findings import Finding


def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    total = sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])
    return total % 10 == 0


PII_PATTERNS: dict[str, str] = {
    "EMAIL": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "CARD": r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)",
    "US_SSN": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "IBAN": r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b",
    "AADHAAR": r"(?<!\d)[2-9]\d{3}\s\d{4}\s\d{4}(?!\d)",
    "PAN": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "IPV4": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "PHONE": r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,5}[\s.-]\d{3,5}(?:[\s.-]\d{2,5})?(?![\w.])",
}
PRIORITY = ["EMAIL", "CARD", "US_SSN", "IBAN", "AADHAAR", "PAN", "IPV4", "PHONE"]


def find_pii(text: str, kinds: list[str] | None = None) -> list[Finding]:
    """PII spans (more specific kinds win when spans overlap). Severity: medium (card/SSN/IBAN: high)."""
    found: list[Finding] = []
    for kind in PRIORITY:
        if kinds and kind not in kinds:
            continue
        for m in re.finditer(PII_PATTERNS[kind], text):
            s = m.group()
            digits = re.sub(r"\D", "", s)
            if kind == "CARD" and not luhn_ok(digits):
                continue
            if kind == "PHONE" and not 9 <= len(digits) <= 15:
                continue
            if any(m.start() < f.end and f.start < m.end() for f in found):
                continue
            sev = "high" if kind in ("CARD", "US_SSN", "IBAN", "AADHAAR") else "medium"
            found.append(Finding(kind=f"pii.{kind.lower()}", severity=sev, detail=kind, start=m.start(),
                                 end=m.end(), excerpt=s[:2] + "***"))
    return sorted(found, key=lambda f: f.start)


def redact(text: str, kinds: list[str] | None = None) -> str:
    """Replace PII with ``[KIND]`` placeholders."""
    for f in sorted(find_pii(text, kinds), key=lambda f: f.start, reverse=True):
        text = text[:f.start] + f"[{f.detail}]" + text[f.end:]
    return text
