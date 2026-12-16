"""Real embedding providers.

- ``OpenAIEmbedder`` / ``AzureOpenAIEmbedder``: HTTP via urllib (no SDK), batched, retried.
- ``SentenceTransformerEmbedder``: local models via sentence-transformers.
- ``HuggingFaceEmbedder``: transformers AutoModel with mean pooling.

Keys come only from the environment (``OPENAI_API_KEY``, ``AZURE_OPENAI_API_KEY``,
``AZURE_OPENAI_ENDPOINT``).
"""
from __future__ import annotations

import os
from typing import Any

from .._optional import require
from ..errors import ConfigError
from ..http import post_json
from ..log import get_logger
from .base import Embedder

log = get_logger("embeddings")

OPENAI_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536}


def _batches(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


class OpenAIEmbedder(Embedder):
    """OpenAI ``/v1/embeddings`` (also works with OpenAI-compatible servers via ``base_url``)."""

    def __init__(self, model: str = "text-embedding-3-small", *, dim: int | None = None, batch_size: int = 64,
                 base_url: str | None = None, api_key: str | None = None, timeout: float = 60) -> None:
        self.name = f"openai/{model}"
        self.model = model
        self.dim = dim or OPENAI_DIMS.get(model, 1536)
        self.requested_dim = dim
        self.version = "1"
        self.batch_size = batch_size
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        if not self._key:
            raise ConfigError("OPENAI_API_KEY is not set (or use --provider mock)")

    def _request(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": batch}
        if self.requested_dim and self.model.startswith("text-embedding-3"):
            payload["dimensions"] = self.requested_dim
        data = post_json(f"{self.base_url}/embeddings", payload, {"Authorization": f"Bearer {self._key}"},
                         timeout=self.timeout)
        rows = sorted(data["data"], key=lambda r: r["index"])
        return [r["embedding"] for r in rows]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in _batches([t if t.strip() else " " for t in texts], self.batch_size):
            out.extend(self._request(batch))
        if out:
            self.dim = len(out[0])
        return out


class AzureOpenAIEmbedder(OpenAIEmbedder):
    """Azure OpenAI embeddings: ``{endpoint}/openai/deployments/{deployment}/embeddings?api-version=...``."""

    def __init__(self, deployment: str | None = None, *, endpoint: str | None = None, api_version: str | None = None,
                 dim: int | None = None, batch_size: int = 64, api_key: str | None = None, timeout: float = 60,
                 model: str | None = None) -> None:
        self.deployment = deployment or model or os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
        self.endpoint = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        self.api_version = api_version or os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self._key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        if not self.endpoint or not self._key:
            raise ConfigError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set (or use --provider mock)")
        self.name = f"azure/{self.deployment}"
        self.model = self.deployment
        self.dim = dim or OPENAI_DIMS.get(self.deployment, 1536)
        self.requested_dim = dim
        self.version = "1"
        self.batch_size = batch_size
        self.timeout = timeout

    def _request(self, batch: list[str]) -> list[list[float]]:
        url = f"{self.endpoint}/openai/deployments/{self.deployment}/embeddings?api-version={self.api_version}"
        payload: dict[str, Any] = {"input": batch}
        if self.requested_dim:
            payload["dimensions"] = self.requested_dim
        data = post_json(url, payload, {"api-key": self._key}, timeout=self.timeout)
        return [r["embedding"] for r in sorted(data["data"], key=lambda r: r["index"])]


class SentenceTransformerEmbedder(Embedder):
    """Local sentence-transformers model (CPU/GPU). ``query_prefix`` supports e5/bge-style instructions."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", *, batch_size: int = 64,
                 device: str | None = None, query_prefix: str = "", doc_prefix: str = "", normalize: bool = True) -> None:
        st = require("sentence_transformers", "sentence-transformers", "local embeddings")
        self._model = st.SentenceTransformer(model, device=device)
        self.name = f"st/{model}"
        get_dim = getattr(self._model, "get_sentence_embedding_dimension", None)
        self.dim = int(get_dim() if get_dim else len(self._model.encode(["x"])[0]))
        self.version = "1"
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.normalize = normalize

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
                                  show_progress_bar=False, convert_to_numpy=True)
        return [list(map(float, v)) for v in vecs]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._encode([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class HuggingFaceEmbedder(Embedder):
    """transformers ``AutoModel`` + attention-masked mean pooling + L2 normalisation."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", *, batch_size: int = 32,
                 device: str | None = None, max_length: int = 512) -> None:
        transformers = require("transformers", "transformers", "Hugging Face embeddings")
        self._torch = require("torch", "torch", "Hugging Face embeddings")
        self._tok = transformers.AutoTokenizer.from_pretrained(model)
        self._model = transformers.AutoModel.from_pretrained(model)
        self.device = device or ("cuda" if self._torch.cuda.is_available() else "cpu")
        self._model.to(self.device).eval()
        self.name = f"hf/{model}"
        self.dim = int(self._model.config.hidden_size)
        self.version = "1"
        self.batch_size = batch_size
        self.max_length = max_length

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        out: list[list[float]] = []
        for batch in _batches(texts, self.batch_size):
            enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.extend(pooled.cpu().tolist())
        return out
