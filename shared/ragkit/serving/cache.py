"""Response cache: Redis when ``REDIS_URL`` is set and redis-py is installed, else an in-memory TTL LRU.

Cache keys must include everything that changes the answer *and who may see it*:
tenant, groups, namespace, question, filter, k and the index generation (bumped on
every ingest). Use :meth:`ResponseCache.make_key`.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from .._optional import require
from ..log import get_logger

log = get_logger("serving.cache")


class ResponseCache:
    """Get/set JSON-serialisable values with a TTL (seconds)."""

    def __init__(self, ttl: float = 300, max_items: int = 2048, redis_url: str | None = None,
                 prefix: str = "ragkit:cache:") -> None:
        self.ttl = ttl
        self.max_items = max_items
        self.prefix = prefix
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._redis: Any = None
        url = redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")
        if url:
            redis = require("redis", "redis", "Redis response cache")
            self._redis = redis.Redis.from_url(url, socket_timeout=2)
        self.backend = "redis" if self._redis is not None else "memory"

    @staticmethod
    def make_key(*parts: Any) -> str:
        """Stable sha256 key of any JSON-serialisable parts."""
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        """Cached value or None (expired entries count as misses)."""
        if self._redis is not None:
            try:
                raw = self._redis.get(self.prefix + key)
            except Exception as exc:  # noqa: BLE001 - a cache outage must not fail the request
                log.warning("redis get failed: %s", exc)
                raw = None
            self._count(raw is not None)
            return json.loads(raw) if raw is not None else None
        with self._lock:
            item = self._mem.get(key)
            if item is None or item[0] < time.monotonic():
                if item is not None:
                    del self._mem[key]
                self.misses += 1
                return None
            self._mem.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` for ``ttl`` seconds (default: the cache TTL)."""
        ttl = self.ttl if ttl is None else ttl
        if self._redis is not None:
            try:
                self._redis.set(self.prefix + key, json.dumps(value, default=str), ex=max(1, int(ttl)))
            except Exception as exc:  # noqa: BLE001
                log.warning("redis set failed: %s", exc)
            return
        with self._lock:
            self._mem[key] = (time.monotonic() + ttl, value)
            self._mem.move_to_end(key)
            while len(self._mem) > self.max_items:
                self._mem.popitem(last=False)

    def delete(self, key: str) -> None:
        if self._redis is not None:
            self._redis.delete(self.prefix + key)
            return
        with self._lock:
            self._mem.pop(key, None)

    def clear(self) -> None:
        """Drop every entry under this cache's prefix."""
        if self._redis is not None:
            for k in self._redis.scan_iter(match=self.prefix + "*"):
                self._redis.delete(k)
            return
        with self._lock:
            self._mem.clear()

    def _count(self, hit: bool) -> None:
        with self._lock:
            if hit:
                self.hits += 1
            else:
                self.misses += 1

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"backend": self.backend, "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "items": len(self._mem) if self._redis is None else None}
