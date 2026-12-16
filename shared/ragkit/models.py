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


# ---------------------------------------------------------------- evaluation
class RetrievalReport(BaseModel):
    """Mean retrieval metrics over a set of cases (``evaluate_retrieval``)."""

    k: int
    n: int = 0
    recall: float = 0.0
    precision: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    hit_rate: float = 0.0
    per_case: list[dict[str, Any]] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Metrics for one evaluation question."""

    question: str
    answer: str = ""
    ground_truth: str = ""
    retrieved: list[str] = Field(default_factory=list)
    relevant: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    hallucinations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class EvalReport(BaseModel):
    """Aggregated evaluation of a pipeline on a dataset (``run_eval``).

    ``metrics`` holds means (``recall@k``, ``precision@k``, ``mrr``, ``ndcg@k``,
    ``hit_rate@k``, ``faithfulness``, ``answer_relevancy``, ``context_precision``,
    ``context_recall``, ``citation_correctness``, ``answer_correctness``,
    ``hallucination_rate``, ``idk_rate``); ``latency`` holds ``p50_ms``/``p95_ms``/
    ``p99_ms``/``mean_ms``; ``cost`` holds token totals and ``cost_per_query_usd``.
    """

    name: str = "run"
    n: int = 0
    k: int = 5
    metrics: dict[str, float] = Field(default_factory=dict)
    latency: dict[str, float] = Field(default_factory=dict)
    cost: dict[str, float] = Field(default_factory=dict)
    cases: list[EvalCaseResult] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""

    def flat(self) -> dict[str, float]:
        """Every number in one dict (metrics, latency and cost), as used by threshold gates."""
        return {**self.metrics, **self.latency, **self.cost}


class ThresholdResult(BaseModel):
    """Outcome of a regression gate (``check_thresholds``)."""

    passed: bool
    failures: list[str] = Field(default_factory=list)
    checked: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed


# ---------------------------------------------------------------- knowledge graph
class Entity(BaseModel):
    """A named entity found in text."""

    name: str
    type: str = "entity"
    start: int = -1
    end: int = -1


class Relation(BaseModel):
    """A (source) -[relation]-> (target) triple with the sentence it came from."""

    source: str
    relation: str
    target: str
    evidence: str = ""
    doc_id: str | None = None
    chunk_id: str | None = None


# ---------------------------------------------------------------- serving API
class QueryRequest(BaseModel):
    """Body of ``POST /v1/query`` and ``/v1/query/stream``. Tenant and groups come from the API key."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=4000)
    k: int | None = Field(None, gt=0, le=50)
    filter: dict[str, Any] | None = None
    namespace: str = Field("default", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")


class IngestDocument(BaseModel):
    """A document sent to ``POST /v1/ingest``."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(None, max_length=128, pattern=r"^[A-Za-z0-9_.\-]+$")
    text: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Body of ``POST /v1/ingest``."""

    model_config = ConfigDict(extra="forbid")

    documents: list[IngestDocument] = Field(..., min_length=1, max_length=1000)
    namespace: str = Field("default", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")


class Job(BaseModel):
    """Status of a background ingestion job."""

    id: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    tenant: str | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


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
