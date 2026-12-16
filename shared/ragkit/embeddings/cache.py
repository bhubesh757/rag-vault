"""SQLite embedding cache keyed on (embedder name, version, dim, sha256(text))."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from ..errors import ConfigError
from ..textutil import sha256
from .base import Embedder


def validate_dims(vectors: list[list[float]], dim: int) -> None:
    """Raise ConfigError if any vector's length differs from ``dim`` or contains NaN."""
    for i, v in enumerate(vectors):
        if len(v) != dim:
            raise ConfigError(f"vector {i} has dimension {len(v)}, expected {dim} "
                              "(embedder changed? rebuild the index)")
        if any(x != x for x in v):
            raise ConfigError(f"vector {i} contains NaN")


class CachedEmbedder(Embedder):
    """Wrap any Embedder with a persistent cache so unchanged text is never re-embedded."""

    def __init__(self, inner: Embedder, path: str | Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.version = inner.version
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (model TEXT, version TEXT, dim INT, h TEXT, vec TEXT, "
                         "PRIMARY KEY (model, version, dim, h))")
        self._db.commit()
        self.hits = 0
        self.misses = 0

    def _key(self) -> tuple[str, str, int]:
        return self.inner.name, self.inner.version, self.inner.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        hashes = [sha256(t) for t in texts]
        found: dict[str, list[float]] = {}
        model, ver, dim = self._key()
        with self._lock:
            for i in range(0, len(hashes), 500):
                part = list(set(hashes[i:i + 500]))
                q = ",".join("?" * len(part))
                for h, vec in self._db.execute(
                        f"SELECT h, vec FROM emb WHERE model=? AND version=? AND dim=? AND h IN ({q})",  # noqa: S608
                        (model, ver, dim, *part)):
                    found[h] = json.loads(vec)
        missing_idx = [i for i, h in enumerate(hashes) if h not in found]
        self.hits += len(texts) - len(missing_idx)
        self.misses += len(missing_idx)
        if missing_idx:
            uniq: dict[str, str] = {}
            for i in missing_idx:
                uniq.setdefault(hashes[i], texts[i])
            new = self.inner.embed(list(uniq.values()))
            self.dim = self.inner.dim
            model, ver, dim = self._key()
            with self._lock:
                self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?,?,?,?,?)",
                                     [(model, ver, dim, h, json.dumps(v)) for h, v in zip(uniq, new)])
                self._db.commit()
            found.update(dict(zip(uniq, new)))
        return [found[h] for h in hashes]

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)

    def stats(self) -> dict[str, int]:
        (n,) = self._db.execute("SELECT COUNT(*) FROM emb").fetchone()
        return {"hits": self.hits, "misses": self.misses, "entries": n}

    def close(self) -> None:
        self._db.close()
