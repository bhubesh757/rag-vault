"""Append-only JSONL audit log with a SHA-256 hash chain (tamper evident).

Each record holds ``ts``, ``event``, fields and ``prev``/``hash``. ``verify()``
recomputes the chain. Do not log raw secrets or full documents; log ids and hashes.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last = self._tail_hash()

    def _tail_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return "0" * 64
        with self.path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        try:
            return json.loads(lines[-1]).get("hash", "0" * 64)
        except (json.JSONDecodeError, IndexError):
            return "0" * 64

    @staticmethod
    def _digest(rec: dict[str, Any]) -> str:
        body = json.dumps({k: v for k, v in rec.items() if k != "hash"}, sort_keys=True, default=str)
        return hashlib.sha256(body.encode()).hexdigest()

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        """Append one event and return the stored record."""
        with _LOCK:
            rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields, "prev": self._last}
            rec["hash"] = self._digest(rec)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self._last = rec["hash"]
        return rec

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def verify(self) -> tuple[bool, int]:
        """(ok, index_of_first_bad_record or -1)."""
        prev = "0" * 64
        for i, rec in enumerate(self.read()):
            if rec.get("prev") != prev or rec.get("hash") != self._digest(rec):
                return False, i
            prev = rec["hash"]
        return True, -1
