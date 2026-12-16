"""Embedders: deterministic mock, OpenAI, Azure OpenAI, sentence-transformers, Hugging Face; SQLite cache."""
from __future__ import annotations

from typing import Any

from ..errors import ConfigError
from .base import Embedder, HashEmbedder
from .cache import CachedEmbedder, validate_dims

PROVIDERS = ("mock", "hash", "openai", "azure", "sentence-transformers", "huggingface")


def get_embedder(cfg_or_name: Any = "mock", **kw: Any) -> Embedder:
    """Build an embedder from a name or an ``EmbeddingConfig``.

    Names: ``mock``/``hash``, ``openai``, ``azure``, ``sentence-transformers`` (alias ``st``),
    ``huggingface`` (alias ``hf``). ``cache_path`` wraps it in :class:`CachedEmbedder`.
    """
    if hasattr(cfg_or_name, "provider"):
        cfg = cfg_or_name
        name = cfg.provider
        kw = {"model": cfg.model, "dim": cfg.dim, "batch_size": cfg.batch_size, "cache_path": cfg.cache_path, **kw}
    else:
        name = str(cfg_or_name)
    cache_path = kw.pop("cache_path", None)
    model = kw.pop("model", None)
    kw = {k: v for k, v in kw.items() if v is not None}
    name = name.lower()
    emb: Embedder
    if name in ("mock", "hash"):
        emb = HashEmbedder(dim=int(kw.get("dim") or 256))
    elif name == "openai":
        from .providers import OpenAIEmbedder
        emb = OpenAIEmbedder(model or "text-embedding-3-small", **kw)
    elif name in ("azure", "azure-openai"):
        from .providers import AzureOpenAIEmbedder
        emb = AzureOpenAIEmbedder(model, **kw)
    elif name in ("sentence-transformers", "st", "sentence_transformers"):
        from .providers import SentenceTransformerEmbedder
        kw.pop("dim", None)
        emb = SentenceTransformerEmbedder(model or "sentence-transformers/all-MiniLM-L6-v2", **kw)
    elif name in ("huggingface", "hf"):
        from .providers import HuggingFaceEmbedder
        kw.pop("dim", None)
        emb = HuggingFaceEmbedder(model or "sentence-transformers/all-MiniLM-L6-v2", **kw)
    else:
        raise ConfigError(f"unknown embedding provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
    return CachedEmbedder(emb, cache_path) if cache_path else emb


__all__ = ["Embedder", "HashEmbedder", "CachedEmbedder", "validate_dims", "get_embedder", "PROVIDERS"]
