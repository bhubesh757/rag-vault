"""Duplicate detection: exact (sha256 of normalised text) and near (MinHash over word shingles, stdlib)."""
from __future__ import annotations

import hashlib
import re
from itertools import combinations

from ..models import Document

_MAX = (1 << 61) - 1


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def exact_duplicates(docs: list[Document]) -> list[list[str]]:
    """Groups of document ids whose normalised text is identical (groups of size >= 2)."""
    groups: dict[str, list[str]] = {}
    for d in docs:
        h = hashlib.sha256(_normalise(d.text).encode()).hexdigest()
        groups.setdefault(h, []).append(d.id)
    return [ids for ids in groups.values() if len(ids) > 1]


def shingles(text: str, n: int = 5) -> set[str]:
    words = _normalise(text).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def minhash(sh: set[str], num_perm: int = 128) -> list[int]:
    """MinHash signature using blake2b with per-permutation salts (deterministic)."""
    if not sh:
        return [_MAX] * num_perm
    hashed = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in sh]
    sig = []
    for i in range(num_perm):
        a = 2 * i + 1 + (i * 0x9E3779B97F4A7C15 % _MAX)
        b = (i * 0xBF58476D1CE4E5B9) % _MAX
        sig.append(min((a * h + b) % _MAX for h in hashed))
    return sig


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def near_duplicates(docs: list[Document], threshold: float = 0.9, num_perm: int = 128,
                    shingle_size: int = 5) -> list[tuple[str, str, float]]:
    """Pairs (id_a, id_b, estimated_jaccard) with similarity >= threshold.

    Uses LSH banding on MinHash signatures to find candidates, then the exact
    Jaccard of the shingle sets to confirm. Exact duplicates are included (1.0).
    """
    shs = {d.id: shingles(d.text, shingle_size) for d in docs}
    sigs = {i: minhash(s, num_perm) for i, s in shs.items()}
    bands, rows = _bands(threshold, num_perm)
    candidates: set[tuple[str, str]] = set()
    for b in range(bands):
        buckets: dict[tuple[int, ...], list[str]] = {}
        for i, sig in sigs.items():
            buckets.setdefault(tuple(sig[b * rows:(b + 1) * rows]), []).append(i)
        for ids in buckets.values():
            for x, y in combinations(sorted(ids), 2):
                candidates.add((x, y))
    out = []
    for x, y in sorted(candidates):
        sim = jaccard(shs[x], shs[y])
        if sim >= threshold:
            out.append((x, y, round(sim, 4)))
    return out


def _bands(threshold: float, num_perm: int) -> tuple[int, int]:
    """Pick (bands, rows) so the LSH S-curve threshold (1/b)^(1/r) sits a bit below ``threshold``."""
    best = (num_perm, 1)
    best_err = 1.0
    for r in range(1, num_perm + 1):
        if num_perm % r:
            continue
        b = num_perm // r
        t = (1 / b) ** (1 / r)
        err = abs(t - max(0.05, threshold - 0.15))
        if err < best_err:
            best, best_err = (b, r), err
    return best


def dedupe(docs: list[Document], threshold: float = 0.9) -> tuple[list[Document], list[str]]:
    """Return (kept, removed_ids), keeping the first document of each near-duplicate cluster."""
    removed: set[str] = set()
    for a, b, _ in near_duplicates(docs, threshold):
        if a not in removed:
            removed.add(b)
    return [d for d in docs if d.id not in removed], sorted(removed)
