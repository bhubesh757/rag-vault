"""Vector store operations: portable backup/restore and a synthetic benchmark (insert rate, latency, recall)."""
from __future__ import annotations

import gzip
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from ..models import Chunk
from ..textutil import percentile
from .base import VectorStore


def backup(store: VectorStore, path: str | Path, namespaces: list[str] | None = None) -> dict[str, int]:
    """Write every (chunk, vector) to a JSONL file (``.gz`` -> gzip). Returns counts per namespace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if p.suffix == ".gz" else open
    counts: dict[str, int] = {}
    with opener(p, "wt", encoding="utf-8") as f:  # type: ignore[operator]
        f.write(json.dumps({"type": "header", "version": 1, "backend": store.backend}) + "\n")
        for ns in namespaces or store.namespaces():
            n = 0
            for c, v in store.export(ns):
                f.write(json.dumps({"ns": ns, "chunk": c.model_dump(), "vector": [round(x, 7) for x in v]}) + "\n")
                n += 1
            counts[ns] = n
    return counts


def restore(path: str | Path, store: VectorStore | None = None, batch: int = 500) -> VectorStore:
    """Load a backup into ``store`` (an InMemoryStore when omitted) and return it."""
    from .memory import InMemoryStore

    target = store or InMemoryStore()
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    buf: dict[str, tuple[list[Chunk], list[list[float]]]] = {}

    def flush(ns: str) -> None:
        cs, vs = buf.pop(ns, ([], []))
        if cs:
            target.upsert(cs, vs, namespace=ns)

    with opener(p, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        for line in f:
            row = json.loads(line)
            if row.get("type") == "header":
                continue
            cs, vs = buf.setdefault(row["ns"], ([], []))
            cs.append(Chunk(**row["chunk"]))
            vs.append(row["vector"])
            if len(cs) >= batch:
                flush(row["ns"])
    for ns in list(buf):
        flush(ns)
    return target


def _rand_vec(rng: random.Random, dim: int) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def benchmark(store: VectorStore, n: int = 2000, dim: int = 128, k: int = 10, queries: int = 50,
              seed: int = 7, namespace: str = "bench", filtered: bool = True) -> dict[str, Any]:
    """Insert ``n`` random vectors, run ``queries`` searches and compare against exact search.

    Returns insert_per_s, search p50/p95 ms, recall@k vs brute force, and filtered-search
    recall (half the vectors tagged tenant=a) to show whether filtering is pre- or post-search.
    """
    rng = random.Random(seed)
    vecs = [_rand_vec(rng, dim) for _ in range(n)]
    chunks = [Chunk(id=f"b{i}", doc_id=f"d{i // 10}", text=f"vector {i}", index=i,
                    metadata={"tenant": "a" if i % 2 == 0 else "b"}) for i in range(n)]
    t0 = time.perf_counter()
    for i in range(0, n, 500):
        store.upsert(chunks[i:i + 500], vecs[i:i + 500], namespace=namespace)
    insert_s = time.perf_counter() - t0
    qs = [_rand_vec(rng, dim) for _ in range(queries)]
    lat, rec, frec = [], [], []
    for q in qs:
        exact = sorted(range(n), key=lambda j: -sum(a * b for a, b in zip(q, vecs[j])))
        gold = {f"b{j}" for j in exact[:k]}
        t = time.perf_counter()
        hits = store.search(q, k=k, namespace=namespace)
        lat.append((time.perf_counter() - t) * 1000)
        rec.append(len(gold & {h.chunk.id for h in hits}) / k)
        if filtered:
            fgold = {f"b{j}" for j in [j for j in exact if j % 2 == 0][:k]}
            fh = store.search(q, k=k, filter={"tenant": "a"}, namespace=namespace)
            leak = any(h.chunk.metadata.get("tenant") != "a" for h in fh)
            frec.append(0.0 if leak else len(fgold & {h.chunk.id for h in fh}) / k)
    try:
        store.delete([c.id for c in chunks], namespace=namespace)
    except Exception:  # noqa: BLE001 - cleanup is best effort
        pass
    return {
        "backend": store.backend, "n": n, "dim": dim, "k": k, "queries": queries,
        "insert_per_s": round(n / insert_s, 1) if insert_s else None,
        "search_p50_ms": round(percentile(lat, 50), 3), "search_p95_ms": round(percentile(lat, 95), 3),
        "recall_at_k": round(sum(rec) / len(rec), 4),
        "filtered_recall_at_k": round(sum(frec) / len(frec), 4) if frec else None,
    }
