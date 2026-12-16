"""Pydantic v2 data models shared by every ragkit module.

Documents are loaded, split into Chunks, embedded and stored; retrieval returns
SearchHits; generation returns an Answer with Citations. ``RAGConfig`` holds the
whole pipeline configuration and can be loaded from JSON (or YAML with PyYAML).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ConfigError


class Document(BaseModel):
    """A loaded source document.

    Common metadata keys: title, format, page, section, tenant, acl (list[str]),
    version, sha256, created_at, tables (list).
    """

    id: str
    text: str
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable piece of a document. ``start``/``end`` are character offsets in the document text."""

    id: str
    doc_id: str
    text: str
    index: int
    start: int = 0
    end: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    parent_id: str | None = None


class SearchHit(BaseModel):
    """One retrieved chunk with its score and the retriever that found it."""

    chunk: Chunk
    score: float
    retriever: str = "dense"
    rank: int = 0


class Citation(BaseModel):
    """A citation of a chunk in a generated answer."""

    chunk_id: str
    source: str
    quote: str = ""


class Answer(BaseModel):
    """A generated answer with citations, the hits used, token usage and latency."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    hits: list[SearchHit] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    flags: list[str] = Field(default_factory=list)


class IngestReport(BaseModel):
    """What an ingest run did."""

    namespace: str = "default"
    documents: int = 0
    chunks: int = 0
    skipped: list[str] = Field(default_factory=list)
    quarantined: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------- configuration
class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkingConfig(_Cfg):
    strategy: str = "recursive"
    size: int = Field(500, gt=0)
    overlap: int = Field(50, ge=0)
    contextual_headers: bool = False
    options: dict[str, Any] = Field(default_factory=dict)


class EmbeddingConfig(_Cfg):
    provider: str = "mock"
    model: str | None = None
    dim: int | None = None
    batch_size: int = Field(64, gt=0)
    cache_path: str | None = None


class StoreConfig(_Cfg):
    backend: str = "memory"
    path: str | None = None
    collection: str = "ragkit"
    options: dict[str, Any] = Field(default_factory=dict)


class RetrievalConfig(_Cfg):
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    k: int = Field(5, gt=0)
    candidates: int = Field(20, gt=0)
    fusion: Literal["rrf", "weighted"] = "rrf"
    weights: list[float] = Field(default_factory=lambda: [0.5, 0.5])
    rerank: Literal["none", "lexical", "cross-encoder", "llm"] = "lexical"
    rerank_model: str | None = None
    query_rewrite: bool = False
    multi_query: int = Field(0, ge=0)
    max_context_tokens: int = Field(3000, gt=0)
    compress: bool = False
    expand_parents: bool = True
    min_score: float = 0.0


class GenerationConfig(_Cfg):
    provider: str = "mock"
    model: str | None = None
    max_tokens: int = Field(512, gt=0)
    system_prompt: str | None = None
    prices: dict[str, list[float]] = Field(default_factory=dict)


class SecurityConfig(_Cfg):
    scan_injection: bool = True
    quarantine_injection: bool = True
    block_query_injection: bool = False
    redact_pii: bool = False
    source_allowlist: list[str] = Field(default_factory=list)
    default_acl: list[str] = Field(default_factory=lambda: ["all"])
    audit_log: str | None = None


class RAGConfig(_Cfg):
    """Whole-pipeline configuration."""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    @classmethod
    def from_file(cls, path: str | Path) -> "RAGConfig":
        """Load from a .json file (or .yaml/.yml when PyYAML is installed)."""
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        raw = p.read_text(encoding="utf-8")
        try:
            if p.suffix.lower() in (".yaml", ".yml"):
                from ._optional import require
                data = require("yaml", "pyyaml", "YAML configs").safe_load(raw) or {}
            else:
                data = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"{p}: cannot parse config: {exc}") from exc
        return cls.from_dict(data, origin=str(p))

    @classmethod
    def from_dict(cls, data: dict[str, Any], origin: str = "config") -> "RAGConfig":
        """Validate a dict, raising :class:`ConfigError` with readable messages."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            msgs = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise ConfigError(f"{origin}: invalid config: {msgs}") from exc

    @classmethod
    def mock(cls) -> "RAGConfig":
        """All-mock configuration (no network, no keys)."""
        return cls()

    def to_file(self, path: str | Path) -> None:
        """Write as pretty JSON."""
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")
