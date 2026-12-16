"""Secret detection (API keys, tokens, private keys, passwords in assignments, connection strings)."""
from __future__ import annotations

import math
import re
from collections import Counter

from .findings import Finding

SECRET_PATTERNS: dict[str, str] = {
    "anthropic_key": r"\bsk-ant-[A-Za-z0-9_-]{20,}",
    "openai_key": r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}",
    "aws_access_key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github_token": r"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
    "slack_token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "google_api_key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "stripe_key": r"\b[rs]k_live_[0-9A-Za-z]{20,}\b",
    "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    "connection_string": r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:/@]+:[^\s@/]+@[^\s/]+",
    "password_assignment": r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*['\"]?(?=[^\s'\"]*[0-9!@#$%^&*])[^\s'\"]{8,}",
}


def _entropy(s: str) -> float:
    c = Counter(s)
    return -sum(n / len(s) * math.log2(n / len(s)) for n in c.values()) if s else 0.0


def scan_text(text: str, entropy_check: bool = True) -> list[Finding]:
    """Return secret findings (severity high). Matches are masked in ``excerpt``."""
    out: list[Finding] = []
    for kind, pat in SECRET_PATTERNS.items():
        for m in re.finditer(pat, text):
            if any(m.start() < f.end and f.start < m.end() for f in out):
                continue
            s = m.group()
            out.append(Finding(kind=f"secret.{kind}", severity="high", detail=kind, start=m.start(), end=m.end(),
                               excerpt=s[:6] + "…" + f"({len(s)} chars)"))
    if entropy_check:
        for m in re.finditer(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{32,}={0,2}(?![A-Za-z0-9+/_-])", text):
            s = m.group()
            if any(m.start() < f.end and f.start < m.end() for f in out):
                continue
            if _entropy(s) > 4.3 and re.search(r"\d", s) and re.search(r"[A-Z]", s) and re.search(r"[a-z]", s):
                out.append(Finding(kind="secret.high_entropy", severity="medium", detail="high-entropy string",
                                   start=m.start(), end=m.end(), excerpt=s[:6] + "…"))
    return sorted(out, key=lambda f: f.start)


def mask_secrets(text: str) -> str:
    for f in sorted(scan_text(text, entropy_check=False), key=lambda f: f.start, reverse=True):
        text = text[:f.start] + f"[REDACTED_{f.detail.upper()}]" + text[f.end:]
    return text
