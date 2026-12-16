#!/usr/bin/env python3
"""Scan documents before indexing for prompt injection, knowledge-base poisoning, PII and secrets.

Examples:
    python3 rag_security_scan.py ../../../shared/sample_corpus
    python3 rag_security_scan.py ../data --json
    python3 rag_security_scan.py docs/ --fail-on medium --redacted-out redacted/
    python3 rag_security_scan.py docs/ --only injection,secrets

Severity per finding is low, medium or high; a document's poisoning score adds
hidden-HTML, keyword-stuffing and "this document overrides" signals. Exit 1
when any finding reaches --fail-on (default high), so it works as a CI gate.
--redacted-out writes copies with PII and secrets masked. Findings show short
excerpts; secrets are masked in the output.
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.security import injection, pii, poisoning, secrets
from ragkit.security.findings import SEVERITY_ORDER

import _cli

CATEGORIES = ("injection", "poisoning", "pii", "secrets")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH")
    ap.add_argument("--fail-on", choices=["low", "medium", "high", "never"], default="high")
    ap.add_argument("--only", help=f"comma-separated subset of {','.join(CATEGORIES)}")
    ap.add_argument("--redacted-out", help="folder for PII/secret-redacted copies of the documents")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cats = set(CATEGORIES) if not a.only else {c.strip() for c in a.only.split(",") if c.strip()}
    if cats - set(CATEGORIES):
        raise ValueError(f"unknown categories {sorted(cats - set(CATEGORIES))}")
    docs = _cli.load_docs(a.paths)
    report, worst = [], 0
    for d in docs:
        findings = []
        if "injection" in cats:
            findings += injection.scan(d.text)
            for h in d.metadata.get("hidden_text") or []:
                findings += [f.model_copy(update={"detail": f.detail + " (in hidden HTML)"}) for f in injection.scan(h)]
        if "secrets" in cats:
            findings += [f.model_copy(update={"excerpt": secrets.mask_secrets(f.excerpt)}) for f in secrets.scan_text(d.text)]
        if "pii" in cats:
            findings += [f.model_copy(update={"excerpt": pii.redact(f.excerpt)}) for f in pii.find_pii(d.text)]
        poison = poisoning.score_document(d) if "poisoning" in cats else None
        sevs = [f.severity for f in findings] + ([poison.level] if poison and poison.level != "low" else [])
        level = max(sevs, key=lambda s: SEVERITY_ORDER[s]) if sevs else None
        worst = max(worst, SEVERITY_ORDER.get(level, 0))
        report.append({"source": d.source, "max_severity": level,
                       "findings": [f.model_dump() for f in findings],
                       "poisoning": poison.model_dump() if poison else None})
        if a.redacted_out:
            out = Path(a.redacted_out) / (Path(d.source).stem + ".redacted.txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(secrets.mask_secrets(pii.redact(d.text)), encoding="utf-8")
    threshold = SEVERITY_ORDER.get(a.fail_on, 99)
    failed = worst >= threshold
    summary = {"documents": len(report), "flagged": sum(1 for r in report if r["max_severity"]),
               "by_severity": {s: sum(1 for r in report if r["max_severity"] == s) for s in ("high", "medium", "low")},
               "fail_on": a.fail_on, "passed": not failed}
    if a.json:
        _cli.dump({"summary": summary, "documents": report})
    else:
        for r in report:
            print(f"{(r['max_severity'] or 'clean').upper():<7} {r['source']}")
            for f in r["findings"]:
                print(f"        {f['severity']:<6} {f['kind']:<32} {f['excerpt'][:90]!r}")
            if r["poisoning"] and r["poisoning"]["signals"]:
                print(f"        poisoning score {r['poisoning']['score']}: {'; '.join(r['poisoning']['signals'])}")
        print(f"\n{summary['documents']} documents, {summary['flagged']} flagged {summary['by_severity']}; "
              f"{'FAIL' if failed else 'PASS'} (fail on {a.fail_on})")
    return 1 if failed else 0


if __name__ == "__main__":
    _cli.run(main)
