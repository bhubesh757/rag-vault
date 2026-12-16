"""Security: PII, secrets, prompt injection, poisoning, ACL/tenant filters, source allowlists, audit log."""
from . import acl, audit, injection, pii, poisoning, secrets, sources
from .findings import Finding, max_severity

__all__ = ["acl", "audit", "injection", "pii", "poisoning", "secrets", "sources", "Finding", "max_severity",
           "scan_document"]


def scan_document(text: str, metadata: dict | None = None) -> dict:
    """Run every scanner on one document; returns findings by category and the max severity."""
    from ..models import Document

    findings = injection.scan(text) + secrets.scan_text(text) + pii.find_pii(text)
    poison = poisoning.score_document(Document(id="x", text=text, source="x", metadata=metadata or {}))
    return {"findings": [f.model_dump() for f in findings], "poisoning": poison.model_dump(),
            "max_severity": max_severity(findings) if findings else ("high" if poison.level == "high" else None)}
