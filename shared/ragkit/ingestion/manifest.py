"""Incremental ingestion manifest and retry helper.

``IngestManifest(path)`` keeps ``source -> {sha256, version, chunk_ids, ingested_at, doc_id}``
in a JSON file. ``plan(docs)`` sorts documents into new / changed / unchanged /
removed so re-ingestion only touches what changed.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from ..errors import IngestionError
from ..log import get_logger
from ..models import Document
from ..textutil import sha256

log = get_logger("ingestion.manifest")
T = TypeVar("T")


def with_retry(fn: Callable[[], T], attempts: int = 3, backoff: float = 0.5,
               retry_on: tuple[type[BaseException], ...] = (Exception,), max_backoff: float = 30.0) -> T:
    """Call ``fn`` up to ``attempts`` times with exponential backoff and jitter."""
    last: BaseException | None = None
    for i in range(max(1, attempts)):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if i + 1 >= attempts:
                break
            delay = min(max_backoff, backoff * (2 ** i)) * (0.5 + random.random() / 2)
            log.warning("attempt %d/%d failed (%s); retrying in %.2fs", i + 1, attempts, exc, delay)
            time.sleep(delay)
    assert last is not None
    raise last


class IngestManifest:
    """JSON manifest of ingested sources, written atomically."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise IngestionError(f"{self.path}: corrupt manifest: {exc}") from exc
            self.entries = data.get("sources", data) if isinstance(data, dict) else {}

    @staticmethod
    def doc_hash(doc: Document) -> str:
        return doc.metadata.get("sha256") or sha256(doc.text)

    def plan(self, docs: list[Document], *, scope: list[str] | None = None) -> dict[str, list[Any]]:
        """Classify docs: ``new``/``changed``/``unchanged`` are Documents, ``removed`` are source strings.

        ``scope``: only sources starting with one of these prefixes count as removed
        when absent (so ingesting one folder does not delete another's entries).
        """
        seen = set()
        plan: dict[str, list[Any]] = {"new": [], "changed": [], "unchanged": [], "removed": []}
        for d in docs:
            seen.add(d.source)
            entry = self.entries.get(d.source)
            if entry is None:
                plan["new"].append(d)
            elif entry.get("sha256") != self.doc_hash(d):
                plan["changed"].append(d)
            else:
                plan["unchanged"].append(d)
        for src in self.entries:
            if src in seen:
                continue
            if scope and not any(src.startswith(s) for s in scope):
                continue
            plan["removed"].append(src)
        return plan

    def record(self, doc: Document, chunk_ids: list[str]) -> None:
        prev = self.entries.get(doc.source, {})
        self.entries[doc.source] = {
            "doc_id": doc.id,
            "sha256": self.doc_hash(doc),
            "version": int(prev.get("version", 0)) + (0 if prev.get("sha256") == self.doc_hash(doc) else 1),
            "chunk_ids": chunk_ids,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

    def remove(self, source: str) -> dict[str, Any] | None:
        return self.entries.pop(source, None)

    def chunk_ids(self, source: str) -> list[str]:
        return list(self.entries.get(source, {}).get("chunk_ids", []))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "sources": self.entries}
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".manifest-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)
