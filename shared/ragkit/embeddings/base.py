"""Embedder interface and the deterministic HashEmbedder used for mock mode and tests."""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod

from ..textutil import STOPWORDS, stable_hash, tokenize


class Embedder(ABC):
    """Abstract embedder. Subclasses set ``name``, ``dim``, ``version`` and implement ``embed``."""

    name: str = "embedder"
    dim: int = 0
    version: str = "1"

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents/passages."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one query (override for models with a query prefix / instruction)."""
        return self.embed([text])[0]

    @property
    def id(self) -> str:
        """Identifier used for cache keys and index compatibility checks."""
        return f"{self.name}:{self.dim}:{self.version}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, dim={self.dim})"


class HashEmbedder(Embedder):
    """Deterministic bag-of-features embedder: hashed word unigrams/bigrams + character trigrams, L2-normalised.

    No model, no network, same vector in every process. Captures lexical overlap,
    not true semantics — use it for tests, demos and CI, never for production quality.
    """

    def __init__(self, dim: int = 256, char_ngrams: bool = True) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim
        self.char_ngrams = char_ngrams
        self.name = "hash"
        self.version = "2"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        words = tokenize(text)
        for w in words:
            h = stable_hash("w:" + w, self.dim * 2)
            v[h % self.dim] += 1.0 if h < self.dim else -1.0
        for a, b in zip(words, words[1:]):
            h = stable_hash(f"b:{a} {b}", self.dim * 2)
            v[h % self.dim] += 0.5 if h < self.dim else -0.5
        if self.char_ngrams:
            for w in re.findall(r"[a-z0-9]+", text.lower()):
                if w in STOPWORDS or len(w) < 4:
                    continue
                padded = f"#{w}#"
                for i in range(len(padded) - 2):
                    h = stable_hash("c:" + padded[i:i + 3], self.dim * 2)
                    v[h % self.dim] += 0.25 if h < self.dim else -0.25
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v] if n else v

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]
