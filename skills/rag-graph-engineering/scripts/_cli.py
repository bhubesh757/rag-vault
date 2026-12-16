"""Shared helpers for the rag-vault skill CLIs (not a CLI itself).

Exit codes: 0 ok, 1 check failed, 2 bad input, 3 missing optional dependency.
``run(main)`` maps ragkit exceptions to those codes; ``quick_index`` loads a
folder, chunks it, embeds it with the deterministic mock embedder and puts it in
an in-memory store so retrieval tools work from a fresh clone with no keys.
The same file is copied into every skill's scripts/ folder.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

# --mock means "no network": set this before ragkit loads so nothing (e.g. tiktoken
# fetching an encoding) tries to download. An explicit RAGKIT_OFFLINE wins.
if "--mock" in sys.argv[1:]:
    os.environ.setdefault("RAGKIT_OFFLINE", "1")

import _bootstrap  # noqa: E402,F401

from ragkit.errors import ConfigError, IngestionError, MissingDependency, RagkitError, StoreError

EXIT_OK, EXIT_FAIL, EXIT_BAD_INPUT, EXIT_MISSING_DEP = 0, 1, 2, 3


def run(main: Callable[[], int | None]) -> None:
    """Call ``main`` and exit with the documented code; print one clear message on errors."""
    try:
        code = main()
    except MissingDependency as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(EXIT_MISSING_DEP)
    except (ConfigError, IngestionError, StoreError, ValueError, KeyError, FileNotFoundError,
            json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(EXIT_BAD_INPUT)
    except RagkitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(EXIT_FAIL)
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        sys.exit(0)
    sys.exit(int(code or 0))


# ----------------------------------------------------------------- output
def to_jsonable(obj: Any) -> Any:
    """Convert pydantic models, tuples, sets and paths into JSON-friendly values."""
    if hasattr(obj, "model_dump"):
        return to_jsonable(obj.model_dump())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def dump(obj: Any) -> None:
    """Print ``obj`` as indented JSON."""
    print(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False, default=str))


def short_source(source: str) -> str:
    return str(source).replace("\\", "/").split("/")[-1]


def hit_row(h: Any, width: int = 160) -> dict[str, Any]:
    """Compact dict for one SearchHit."""
    c = h.chunk
    return {"rank": h.rank, "id": c.id, "score": round(float(h.score), 4), "retriever": h.retriever,
            "source": c.metadata.get("source", c.doc_id), "section": c.metadata.get("section"),
            "text": c.text if width <= 0 else (c.text[:width] + ("..." if len(c.text) > width else ""))}


def print_hits(hits: Iterable[Any], width: int = 120) -> None:
    hits = list(hits)
    if not hits:
        print("(no results)")
        return
    for i, h in enumerate(hits, 1):
        c = h.chunk
        snippet = " ".join(c.text.split())
        if len(snippet) > width:
            snippet = snippet[:width] + "..."
        print(f"{i:>2}. {h.score:8.4f}  {c.id}  [{short_source(c.metadata.get('source', c.doc_id))}]  "
              f"({h.retriever})")
        print(f"      {snippet}")


# ----------------------------------------------------------------- inputs
FORMAT_ALIASES = {"md": "markdown", "markdown": "markdown", "txt": "text", "htm": "html", "jsonl": "json"}


def parse_filter(items: Iterable[str] | None) -> dict[str, Any] | None:
    """``["tenant=acme", "acl=hr,all"]`` -> ``{"tenant": "acme", "acl": ["hr", "all"]}``."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"filter must look like key=value, got '{item}'")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"empty filter key in '{item}'")
        out[k] = [x.strip() for x in v.split(",") if x.strip()] if "," in v else v.strip()
        if k == "format":  # loaders record "markdown"/"text"/"html"; accept file extensions too
            vals = out[k] if isinstance(out[k], list) else [out[k]]
            vals = [FORMAT_ALIASES.get(x.lower(), x) for x in vals]
            out[k] = vals if len(vals) > 1 else vals[0]
    return out or None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines and ``#`` comments; errors name the line."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    rows = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{n}: invalid JSON: {exc}") from exc
    return rows


def read_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON: {exc}") from exc


def load_docs(paths: Iterable[str], recursive: bool = True) -> list[Any]:
    """Load documents from files and folders; raise IngestionError when nothing loads."""
    from ragkit.ingestion import load_path

    docs = []
    for p in paths:
        if not Path(p).exists():
            raise IngestionError(f"path not found: {p}")
        docs.extend(load_path(p, recursive=recursive))
    if not docs:
        raise IngestionError(f"no supported documents found in: {', '.join(map(str, paths))}")
    return docs


# ----------------------------------------------------------------- indexing
class QuickIndex:
    """Chunks + embedder + vector store + BM25 index over a set of documents."""

    def __init__(self, docs: list[Any], strategy: str = "recursive", size: int = 500, overlap: int = 50,
                 embedder: Any = None, store: Any = None, namespace: str = "default") -> None:
        from ragkit.chunking import chunk_documents
        from ragkit.embeddings import HashEmbedder
        from ragkit.retrieval import BM25Index, DenseRetriever
        from ragkit.vectorstores import InMemoryStore

        self.docs = docs
        all_chunks = chunk_documents(docs, strategy, size=size, overlap=overlap)
        self.parents = {c.id: c for c in all_chunks if c.metadata.get("is_parent")}
        self.chunks = [c for c in all_chunks if not c.metadata.get("is_parent")]
        self.embedder = embedder or HashEmbedder()
        self.store = store or InMemoryStore()
        self.namespace = namespace
        if self.chunks:
            vectors = self.embedder.embed([c.text for c in self.chunks])
            self.store.upsert(self.chunks, vectors, namespace=namespace)
        self.dense = DenseRetriever(self.store, self.embedder, namespace)
        self.bm25 = BM25Index(self.chunks)

    def hybrid(self, fusion: str = "rrf", weights: tuple[float, float] = (0.5, 0.5), candidates: int = 20) -> Any:
        from ragkit.retrieval import HybridRetriever

        return HybridRetriever(self.dense, self.bm25, mode=fusion, weights=weights, candidates=candidates)


def quick_index(paths: Iterable[str], **kw: Any) -> QuickIndex:
    return QuickIndex(load_docs(list(paths)), **kw)


def get_llm_for(args: Any) -> Any:
    """``--mock`` (or MOCK_LLM=1) -> MockLLM; otherwise the provider named by ``--llm``."""
    from ragkit.llm import MockLLM, get_llm

    if getattr(args, "mock", False) or os.environ.get("MOCK_LLM") == "1":
        return MockLLM()
    return get_llm(getattr(args, "llm", None) or "mock")


def gold_match(source: str, gold: Iterable[str]) -> bool:
    """True when a chunk source matches one of the gold sources (by path suffix or file name)."""
    s = str(source).replace("\\", "/")
    return any(s.endswith(str(g).replace("\\", "/")) or short_source(s) == short_source(str(g)) for g in gold)


def build_pipeline(config_path: str | None = None, mock: bool = False, **overrides: Any) -> Any:
    """A RAGPipeline from a config file (or defaults). ``mock`` forces mock embedder + LLM and a local store."""
    from ragkit.models import RAGConfig
    from ragkit.pipeline import RAGPipeline

    cfg = RAGConfig.from_file(config_path) if config_path else RAGConfig.mock()
    if overrides:
        data = cfg.model_dump()
        for section, values in overrides.items():
            data.setdefault(section, {}).update(values)
        cfg = RAGConfig.from_dict(data)
    if mock:
        cfg = cfg.model_copy(deep=True)
        cfg.embedding.provider, cfg.embedding.model = "mock", None
        cfg.generation.provider, cfg.generation.model = "mock", None
        if cfg.retrieval.rerank == "cross-encoder":
            cfg.retrieval.rerank = "lexical"
        if cfg.store.backend not in ("memory", "faiss"):
            cfg.store.backend, cfg.store.path = "memory", None
    return RAGPipeline(cfg)
