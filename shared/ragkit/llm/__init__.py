"""LLM providers: mock (deterministic, extractive), OpenAI, Azure OpenAI, Anthropic."""
from __future__ import annotations

from typing import Any

from ..errors import ConfigError
from .base import IDK, LLM, LLMResult, MockLLM

PROVIDERS = ("mock", "openai", "azure", "anthropic")


def get_llm(name: Any = "mock", **kw: Any) -> LLM:
    """Build an LLM from a name or a ``GenerationConfig`` (``provider``, ``model``)."""
    if hasattr(name, "provider"):
        cfg = name
        name = cfg.provider
        kw = {"model": cfg.model, **kw}
    kw = {k: v for k, v in kw.items() if v is not None}
    n = str(name).lower()
    if n == "mock":
        return MockLLM()
    from . import providers
    if n == "openai":
        return providers.OpenAIChat(**kw)
    if n in ("azure", "azure-openai"):
        return providers.AzureOpenAIChat(**kw)
    if n in ("anthropic", "claude"):
        return providers.AnthropicChat(**kw)
    raise ConfigError(f"unknown LLM provider '{name}'. Choose from: {', '.join(PROVIDERS)}")


__all__ = ["LLM", "LLMResult", "MockLLM", "IDK", "get_llm", "PROVIDERS"]
