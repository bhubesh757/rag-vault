"""Chat providers over raw HTTP (urllib, no SDK): OpenAI, Azure OpenAI, Anthropic.

Keys and endpoints come from environment variables only. Non-streaming calls are
retried with backoff on 429/5xx; streaming calls parse server-sent events.
"""
from __future__ import annotations

import os
from typing import Any, Iterator

from ..errors import ConfigError, ProviderError
from ..http import post_json, stream_sse
from .base import LLM, LLMResult


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": prompt}]


class OpenAIChat(LLM):
    """OpenAI Chat Completions (also OpenAI-compatible servers via ``OPENAI_BASE_URL``)."""

    def __init__(self, model: str | None = None, *, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 120, temperature: float | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.name = f"openai/{self.model}"
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self._key:
            raise ConfigError("OPENAI_API_KEY is not set (or use --mock)")
        self.timeout = timeout
        self.temperature = temperature

    def _url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    def _payload(self, prompt: str, system: str | None, max_tokens: int, stream: bool) -> dict[str, Any]:
        p: dict[str, Any] = {"model": self.model, "messages": _messages(prompt, system),
                             "max_completion_tokens": max_tokens}
        if self.temperature is not None:
            p["temperature"] = self.temperature
        if stream:
            p["stream"] = True
            p["stream_options"] = {"include_usage": True}
        return p

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> LLMResult:
        data = post_json(self._url(), self._payload(prompt, system, max_tokens, False), self._headers(),
                         timeout=self.timeout)
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        return LLMResult(text=text, input_tokens=int(usage.get("prompt_tokens", 0)),
                         output_tokens=int(usage.get("completion_tokens", 0)), model=data.get("model", self.model))

    def stream(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> Iterator[str]:
        for ev in stream_sse(self._url(), self._payload(prompt, system, max_tokens, True), self._headers(),
                             timeout=self.timeout):
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    yield piece


class AzureOpenAIChat(OpenAIChat):
    """Azure OpenAI chat deployment: ``{endpoint}/openai/deployments/{deployment}/chat/completions``."""

    def __init__(self, deployment: str | None = None, *, endpoint: str | None = None, api_version: str | None = None,
                 api_key: str | None = None, timeout: float = 120, model: str | None = None,
                 temperature: float | None = None) -> None:
        self.deployment = deployment or model or os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini")
        self.endpoint = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        self.api_version = api_version or os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self._key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        if not self.endpoint or not self._key:
            raise ConfigError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set (or use --mock)")
        self.model = self.deployment
        self.name = f"azure/{self.deployment}"
        self.timeout = timeout
        self.temperature = temperature

    def _url(self) -> str:
        return f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions?api-version={self.api_version}"

    def _headers(self) -> dict[str, str]:
        return {"api-key": self._key or ""}

    def _payload(self, prompt: str, system: str | None, max_tokens: int, stream: bool) -> dict[str, Any]:
        p = super()._payload(prompt, system, max_tokens, stream)
        p.pop("model", None)
        return p


class AnthropicChat(LLM):
    """Anthropic Messages API (``POST /v1/messages``) over raw HTTP.

    Default model ``claude-opus-5-5`` (override with ``ANTHROPIC_MODEL``). ``max_tokens``
    is sent exactly as given; current models can count thinking against it, so pass
    ``min_max_tokens`` (e.g. 4096) to apply a floor. ``effort`` maps to ``output_config.effort``.
    """

    API_VERSION = "2023-06-01"

    def __init__(self, model: str | None = None, *, api_key: str | None = None, base_url: str | None = None,
                 timeout: float = 300, effort: str | None = None, min_max_tokens: int = 0) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")
        self.name = f"anthropic/{self.model}"
        self._key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._key:
            raise ConfigError("ANTHROPIC_API_KEY is not set (or use --mock)")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        self.timeout = timeout
        self.effort = effort or os.environ.get("ANTHROPIC_EFFORT") or None
        self.min_max_tokens = min_max_tokens

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._key or "", "anthropic-version": self.API_VERSION}

    def _payload(self, prompt: str, system: str | None, max_tokens: int, stream: bool) -> dict[str, Any]:
        p: dict[str, Any] = {"model": self.model, "max_tokens": max(max_tokens, self.min_max_tokens),
                             "messages": [{"role": "user", "content": prompt}]}
        if system:
            p["system"] = system
        if self.effort:
            p["output_config"] = {"effort": self.effort}
        if stream:
            p["stream"] = True
        return p

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> LLMResult:
        data = post_json(f"{self.base_url}/v1/messages", self._payload(prompt, system, max_tokens, False),
                         self._headers(), timeout=self.timeout)
        if data.get("stop_reason") == "refusal":
            raise ProviderError("the model declined the request (stop_reason=refusal)")
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return LLMResult(text=text, input_tokens=int(usage.get("input_tokens", 0)),
                         output_tokens=int(usage.get("output_tokens", 0)), model=data.get("model", self.model))

    def stream(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> Iterator[str]:
        for ev in stream_sse(f"{self.base_url}/v1/messages", self._payload(prompt, system, max_tokens, True),
                             self._headers(), timeout=self.timeout):
            if ev.get("type") == "content_block_delta":
                delta = ev.get("delta") or {}
                if delta.get("type") == "text_delta":
                    yield delta.get("text", "")
            elif ev.get("type") == "error":
                raise ProviderError(str(ev.get("error"))[:300])


def get_llm(name: Any = "mock", **kw: Any) -> LLM:
    """Build an LLM by name (``mock``, ``openai``, ``azure``, ``anthropic``); see :func:`ragkit.llm.get_llm`."""
    from . import get_llm as _get_llm
    return _get_llm(name, **kw)
