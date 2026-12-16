# rag-vault architecture and build contract

This is the contract every contributor (human or agent) builds against. If code
and this file disagree, fix one of them in the same change.

## 1. Repository layout and ownership

```
rag-vault/
├── skills/<12 rag-* skills>/          # Claude skills: SKILL.md + scripts/ + data/ + templates/ + references/
│   └── <skill>/scripts/_bootstrap.py  # makes `import ragkit` work in repo and after install
│   └── <skill>/vendor.json            # {"scripts/vendor/ragkit": "shared/ragkit"} -> installer copies ragkit in
├── shared/ragkit/                     # the Python library every tool uses (pip install -e shared/)
├── shared/pyproject.toml
├── prompts/<14 areas>/*.md            # reusable prompt library ({{variables}})
├── examples/<4 projects>/             # runnable end-to-end projects (run.py --mock)
├── adapters/codex/                    # ChatGPT / Codex adapter files
├── docs/                              # ARCHITECTURE, QUICKSTART, TOOLS, CODEX, PATTERNS
├── tests/selftest.py                  # one command, runs every CLI + unit tests
├── tests/unit/test_*.py               # unittest (pytest also runs them)
├── AGENTS.md                          # repository guidance for Codex / ChatGPT agents
├── install_skills.py                  # stdlib-only installer (vendors shared code)
├── .claude-plugin/marketplace.json
├── requirements.txt                   # core: pydantic>=2
└── requirements-optional.txt          # every optional backend
```

| Owner | Files |
|---|---|
| Developer | `shared/ragkit/**`, `shared/pyproject.toml`, `skills/*/scripts/*.py`, `skills/*/data/**`, `skills/*/templates/**`, `skills/*/vendor.json`, `requirements*.txt` |
| Prompt engineer | `skills/*/SKILL.md`, `skills/*/references/**`, `prompts/**`, `AGENTS.md`, `adapters/codex/**`, `docs/CODEX.md`, `docs/PATTERNS.md`, `skills/rag-prompt-engineering/scripts/prompt_*.py` |
| Tester | `tests/**` |
| Integrator | `examples/**`, `README.md`, `docs/QUICKSTART.md`, `docs/TOOLS.md`, `docs/ARCHITECTURE.md`, `install_skills.py`, `.claude-plugin/**` |

Nobody edits another owner's files; file an issue in the review notes instead.

## 2. Dependency policy

- Core needs only Python 3.10+ and `pydantic>=2`. `numpy` is used when present, never required.
- Every other backend is optional and imported lazily inside the function or class
  that needs it. A missing package raises `ragkit.errors.MissingDependency`
  with the `pip install` line; CLIs turn that into exit code 3 and one clear message.
- Mock mode (`--mock`, or provider `"mock"`) never touches the network and never
  needs an API key. Mock providers are deterministic.
- Secrets come only from environment variables (`OPENAI_API_KEY`,
  `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `ANTHROPIC_API_KEY`,
  `PINECONE_API_KEY`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `PG_DSN`,
  `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD`, `REDIS_URL`, `RAG_API_KEYS`). Never in files.

## 3. ragkit modules and key APIs

All public functions have type hints and docstrings. Pydantic v2 models live in
`ragkit/models.py`. Logging via `ragkit.log.get_logger(name)` (stdlib logging,
level from `RAGKIT_LOG_LEVEL`).

```python
# ragkit/models.py
class Document(BaseModel):      id: str; text: str; source: str; metadata: dict[str, Any] = {}
                                # metadata keys used across the kit: title, format, page, section, tenant,
                                # acl (list[str]), version, sha256, created_at, tables (list)
class Chunk(BaseModel):         id: str; doc_id: str; text: str; index: int; start: int; end: int
                                metadata: dict[str, Any] = {}; parent_id: str | None = None
class SearchHit(BaseModel):     chunk: Chunk; score: float; retriever: str = "dense"; rank: int = 0
class Citation(BaseModel):      chunk_id: str; source: str; quote: str = ""
class Answer(BaseModel):        question: str; answer: str; citations: list[Citation] = []
                                hits: list[SearchHit] = []; usage: dict[str, float] = {}; latency_ms: float = 0
class RAGConfig(BaseModel):     chunking: ChunkingConfig; embedding: EmbeddingConfig; store: StoreConfig
                                retrieval: RetrievalConfig; generation: GenerationConfig
                                @classmethod from_file(path) (json, or yaml if pyyaml)
```

| Module | Must provide |
|---|---|
| `ragkit/ingestion/loaders.py` | `load_path(path, recursive=True) -> list[Document]`, `load_url(url, timeout=20)`. Formats: pdf (pypdf), docx (python-docx), csv, xlsx (openpyxl), html/htm (stdlib html.parser), md, txt, json/jsonl, images via OCR (pytesseract + Pillow, optional). Registry `LOADERS: dict[ext, callable]`. |
| `ragkit/ingestion/parser.py` | `parse_structure(doc) -> list[Section]` (headings, paragraphs, tables, code blocks), `extract_tables(doc)` |
| `ragkit/ingestion/metadata.py` | `extract_metadata(doc) -> dict` (title, format, language guess, word/char count, dates found, headings, sha256) |
| `ragkit/ingestion/cleaner.py` | `clean_text(text, *, collapse_whitespace=True, fix_hyphenation=True, strip_boilerplate=True) -> str` |
| `ragkit/ingestion/dedup.py` | `exact_duplicates(docs)`, `near_duplicates(docs, threshold=0.9)` (MinHash/SimHash on shingles, stdlib) |
| `ragkit/ingestion/manifest.py` | `IngestManifest(path)`: JSON file of source -> {sha256, version, chunk_ids, ingested_at}; `plan(docs) -> {new, changed, unchanged, removed}`; incremental ingest; `with_retry(fn, attempts=3, backoff=0.5)` |
| `ragkit/tokens.py` | `count_tokens(text, model="cl100k_base") -> int` (tiktoken if installed and the encoding loads, else a regex estimate; never raises) |
| `ragkit/chunking/strategies.py` | `chunk_document(doc, strategy, **opts) -> list[Chunk]`; strategies: `fixed`, `recursive`, `token`, `semantic`, `structure`, `markdown`, `parent_child`, `sliding_window`, `table`, `code`. `STRATEGIES` registry. Chunk ids `f"{doc.id}#{index}"`; parent chunks `f"{doc.id}#p{n}"`. |
| `ragkit/chunking/analysis.py` | `chunk_stats(chunks)`, `overlap_report(chunks)`, `visualize(text, chunks, fmt="text"\|"html")` |
| `ragkit/embeddings/base.py` | `Embedder` ABC: `name`, `dim`, `version`, `embed(texts) -> list[list[float]]`, `embed_query(text)`; `HashEmbedder(dim=256)` deterministic mock (word + char-trigram hashing, L2-normalised) |
| `ragkit/embeddings/providers.py` | `OpenAIEmbedder`, `AzureOpenAIEmbedder` (HTTP via urllib, batched, retry), `SentenceTransformerEmbedder`, `HuggingFaceEmbedder` (transformers mean pooling) |
| `ragkit/embeddings/cache.py` | `CachedEmbedder(inner, path)` SQLite cache keyed on (name, version, sha256(text)); `validate_dims(vectors, dim)` |
| `ragkit/embeddings/__init__.py` | `get_embedder(cfg_or_name, **kw)` with names `mock`/`hash`, `openai`, `azure`, `sentence-transformers`, `huggingface` |
| `ragkit/vectorstores/base.py` | `VectorStore` ABC: `upsert(chunks, vectors, namespace="default")`, `delete(ids, namespace)`, `delete_where(filter, namespace)`, `search(vector, k=5, filter=None, namespace="default") -> list[SearchHit]`, `count(namespace)`, `save(path)`, `load(path)`. Filter = dict of metadata equality, list = "any of", e.g. `{"tenant": "acme", "acl": ["hr", "all"]}` |
| `ragkit/vectorstores/memory.py` | `InMemoryStore` (cosine, numpy if present, JSON persistence; namespaces fully isolated) |
| `ragkit/vectorstores/{faiss,chroma,qdrant,pgvector,pinecone,weaviate}_store.py` | Same interface per backend. `get_store(cfg_or_name, **kw)` in `__init__`; names `memory`, `faiss`, `chroma`, `qdrant`, `pgvector`, `pinecone`, `weaviate` |
| `ragkit/vectorstores/ops.py` | `backup(store, path)`, `restore(path)`, `benchmark(store, n, dim, k, queries)` |
| `ragkit/retrieval/bm25.py` | `BM25Index(chunks, k1=1.5, b=0.75)`, `.search(query, k, filter=None)` (stdlib tokenizer, stopwords) |
| `ragkit/retrieval/dense.py` | `DenseRetriever(store, embedder, namespace)` `.search(query, k, filter)` |
| `ragkit/retrieval/hybrid.py` | `reciprocal_rank_fusion(result_lists, k=60)`, `weighted_fusion(lists, weights)`, `HybridRetriever(dense, sparse, mode="rrf")` |
| `ragkit/retrieval/query.py` | `rewrite(query, history=None, llm=None)`, `multi_query(query, n=3, llm=None)`, `decompose(query, llm=None)`, `hyde(query, llm)`; heuristic fallbacks when `llm` is None |
| `ragkit/retrieval/rerank.py` | `Reranker` ABC; `LexicalReranker` (default, no deps), `CrossEncoderReranker(model)` (sentence-transformers), `LLMReranker(llm)` |
| `ragkit/retrieval/context.py` | `build_context(hits, max_tokens=3000, dedupe=True, order="relevance"\|"source") -> ContextBundle(text, chunk_ids, tokens)`; `compress(hits, query)` (keep query-relevant sentences); `expand_to_parents(hits, parent_lookup)`; `contextual_header(chunk)` (contextual retrieval: doc title + section prepended before embedding) |
| `ragkit/llm/base.py` | `LLM` ABC: `complete(prompt, system=None, max_tokens=512) -> LLMResult(text, input_tokens, output_tokens)`, `stream(...)` iterator; `MockLLM`: extractive, deterministic, answers from `[c1]`-tagged context lines and cites them; if context has nothing relevant it says "I don't know based on the provided documents." |
| `ragkit/llm/providers.py` | `OpenAIChat`, `AzureOpenAIChat`, `AnthropicChat` (urllib, no SDK required); `get_llm(name)` |
| `ragkit/prompts.py` | `RAG_ANSWER_PROMPT`, `render(template, **vars)`, citation format `[chunk_id]` |
| `ragkit/pipeline.py` | `RAGPipeline(config, embedder=None, store=None, llm=None)`; `.ingest(paths_or_docs, namespace="default", tenant=None) -> IngestReport`; `.retrieve(question, k, filter, namespace)`; `.query(question, filter=None, namespace="default", user_groups=None) -> Answer`; `.stream(question, ...)`. `RAGPipeline.mock()` = everything mock + memory store. |
| `ragkit/evaluation/retrieval_metrics.py` | `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `hit_rate_at_k`, `evaluate_retrieval(cases, k)` |
| `ragkit/evaluation/answer_metrics.py` | `faithfulness(answer, contexts)`, `answer_relevancy(question, answer)`, `context_precision`, `context_recall(ground_truth, contexts)`, `citation_correctness(answer, valid_ids, gold_ids)`, `detect_hallucinations(answer, contexts) -> list[str]` (heuristic token/claim overlap; optional `judge=LLM`) |
| `ragkit/evaluation/benchmark.py` | `run_eval(pipeline, dataset) -> EvalReport` (all metrics + latency p50/p95, tokens, cost per query from a price table), `compare(reports)`, regression gate `check_thresholds(report, thresholds)`; adapters `ragas_eval(...)`, `deepeval_eval(...)` (optional) |
| `ragkit/graph/extract.py` | `extract_entities(text, llm=None)`, `extract_relations(text, entities, llm=None)` (heuristic: capitalised spans + patterns like "X is the CEO of Y", "X works at Y", "X acquired Y", "X is located in Y", "X depends on Y") |
| `ragkit/graph/kg.py` | `KnowledgeGraph` (in-memory adjacency, networkx export if installed): `add_entity`, `add_relation`, `resolve_entities(threshold)`, `neighbors`, `traverse(start, hops)`, `shortest_path`, `to_mermaid()`, `to_json()`, `from_documents(docs)`; `Neo4jGraph` adapter (optional `neo4j` driver) |
| `ragkit/graph/retriever.py` | `GraphRetriever(kg, chunks).search(query, hops=2)`, `GraphVectorHybrid(graph_retriever, dense)`, `multi_hop_answer(question, ...)` |
| `ragkit/agentic/workflow.py` | `build_agentic_rag(pipeline, llm=None, checkpoint_path=None, require_approval=False)`: LangGraph `StateGraph` when installed (nodes: plan, retrieve, research, rerank, generate, reflect/verify, human_review), else `FallbackGraph` running the same node functions in order with SQLite checkpointing. `.invoke({"question": ...}, thread_id=...) -> dict` |
| `ragkit/security/*.py` | `pii.find_pii(text)`, `pii.redact(text)`; `injection.scan(text) -> list[Finding]` (prompt injection in docs or queries); `acl.filter_for_user(groups, tenant) -> dict filter`; `acl.assert_tenant_isolation(store, tenants)`; `secrets.scan_text(text)`; `sources.validate_source(url_or_path, allowlist)`; `audit.AuditLog(path).record(event, **fields)` (JSONL, append-only); `poisoning.score_document(doc)` |
| `ragkit/serving/api.py` | `create_app(pipeline=None, api_keys=None) -> FastAPI`: `GET /health`, `GET /metrics` (Prometheus text), `POST /v1/ingest`, `POST /v1/query`, `POST /v1/query/stream` (SSE), `GET /v1/jobs/{id}`; auth header `X-API-Key`; key -> tenant + groups map from `RAG_API_KEYS` (JSON) or arg; tenant forced into every filter |
| `ragkit/serving/cache.py` | `ResponseCache` (Redis if `REDIS_URL` and redis-py, else in-memory TTL LRU) |
| `ragkit/serving/worker.py` | `IngestQueue` (in-process thread queue; Redis list when configured), job status |
| `ragkit/serving/monitor.py` | `Metrics` (counters, latency histogram, p50/p95/p99), `prometheus_text()`, alert rules check |

## 4. CLI tools (one file each, thin wrappers over ragkit)

Conventions: `#!/usr/bin/env python3`, module docstring with usage examples
(first line = one-sentence summary, used to generate docs/TOOLS.md),
`argparse`, `--help`, `--json` for machine-readable output where it makes sense,
`--mock` when a model is involved, exit 0 ok / 1 check failed / 2 bad input /
3 missing optional dependency. First import line: `import _bootstrap  # noqa: F401`.

| Skill | Tool | Main commands |
|---|---|---|
| rag-architecture-design | `rag_architect.py` | `recommend --requirements req.json [--json]` -> pattern, components, store, mermaid, cost estimate; `diagram --pattern basic\|advanced\|hybrid\|agentic\|graph\|multimodal\|hierarchical\|enterprise\|streaming\|multi-tenant`; `estimate --docs N --avg-pages P --queries-per-day Q` |
| rag-document-ingestion | `document_loader.py` | `PATH... [--recursive] [--json] [--url URL]` |
| | `document_parser.py` | `FILE [--tables] [--json]` |
| | `metadata_extractor.py` | `PATH... [--json]` |
| | `document_cleaner.py` | `FILE [--out FILE]` |
| | `deduplicator.py` | `PATH... [--threshold 0.9] [--json]` |
| | `ingest_pipeline.py` | `PATH --manifest m.json [--store-path idx.json] [--retries 3]` (incremental: new/changed/unchanged/removed) |
| rag-chunking-engineering | `chunking_engine.py` | `FILE --strategy S [--size 500 --overlap 50] [--json]`; `--list` |
| | `chunk_visualizer.py` | `FILE --strategy S [--html out.html]` |
| | `token_analyzer.py` | `PATH... [--model cl100k_base] [--price-per-1k 0.0001]` |
| | `chunk_compare.py` | `FILE --strategies fixed,recursive,markdown --queries q.jsonl [--k 5]` (stats + overlap + recall@k per strategy) |
| rag-embedding-engineering | `embedding_generator.py` | `PATH --provider mock\|openai\|azure\|sentence-transformers\|huggingface [--model M] [--batch 64] [--cache emb.db] [--out vectors.jsonl]` |
| | `embedding_benchmark.py` | `--providers mock,sentence-transformers --queries q.jsonl --docs DIR [--k 5]` |
| rag-vector-database | `vector_store.py` | `--backend memory\|faiss\|chroma\|qdrant\|pgvector\|pinecone\|weaviate --path P` + `index DIR`, `search "q" [--filter k=v] [--namespace N]`, `delete ID...`, `count`, `backup FILE`, `restore FILE` |
| | `vectordb_benchmark.py` | `--backends memory,faiss,chroma,qdrant --n 2000 --dim 128 --k 10` (insert/s, p50/p95 search, recall vs exact) |
| rag-retrieval-optimization | `retriever.py` | `--docs DIR "query" --mode dense\|bm25` |
| | `hybrid_search.py` | `--docs DIR "query" [--fusion rrf\|weighted] [--filter k=v]` |
| | `reranker.py` | `--docs DIR "query" [--reranker lexical\|cross-encoder\|llm] [--candidates 30 --top 5]` |
| | `query_rewriter.py` | `"query" [--history h.json] [--mode rewrite\|multi\|decompose\|hyde] [--mock]` |
| | `context_builder.py` | `--docs DIR "query" [--max-tokens 1500] [--compress]` |
| | `retrieval_debugger.py` | `--docs DIR --queries q.jsonl` -> per query: each retriever's ranks for the gold chunk, where it was lost |
| rag-prompt-engineering | `prompt_render.py` | `list`, `show ID`, `render ID --var k=v ... [--vars vars.json]`, `check` (every prompt has required sections and declared variables) |
| rag-graph-engineering | `graph_builder.py` | `--docs DIR --out kg.json [--mermaid kg.md] [--neo4j]` |
| | `graph_query.py` | `--graph kg.json --docs DIR "question" [--hops 2] [--mock]` |
| rag-agentic-workflows | `agentic_rag.py` | `--docs DIR "question" [--mock] [--checkpoint cp.db --thread T] [--approve]` |
| rag-evaluation-benchmarking | `rag_evaluator.py` | `--docs DIR --dataset eval.jsonl [--mock] [--thresholds t.json] [--out report.json]` |
| | `rag_benchmark.py` | `--docs DIR --dataset eval.jsonl --configs a.json,b.json [--mock]` |
| rag-production-engineering | `rag_pipeline.py` | `--docs DIR "question" [--config c.json] [--mock] [--stream]` |
| | `rag_api.py` | `serve [--host --port] [--docs DIR] [--mock]`; `smoke` (in-process TestClient checks) |
| | `rag_monitor.py` | `--log requests.jsonl [--alerts alerts.json]` or `demo` |
| rag-security-engineering | `rag_security_scan.py` | `PATH... [--json]` (injection, poisoning, PII, secrets per document; exit 1 on high findings) |
| | `tenant_isolation_test.py` | `[--backend memory]` (seeds 2 tenants, runs cross-tenant queries, must leak nothing) |

`skills/<skill>/data/` holds small sample inputs so every command above runs
from a fresh clone. A shared sample corpus lives in `shared/sample_corpus/`
(~8 short Markdown/HTML/CSV/JSON docs about a fictional company "Northwind
Robotics": products, refund policy, security policy, org chart with people and
relations, incident runbook, pricing table) plus `shared/sample_corpus/eval.jsonl`
(question, ground_truth, gold_chunk_sources).

## 5. Prompt format (`prompts/<area>/<id>.md`)

```markdown
---
id: architecture.design-rag-system
title: Design a production RAG system
area: architecture
variables: [document_count, document_formats, queries_per_day, cloud_provider, vector_database, llm_provider]
---
## ROLE
## OBJECTIVE
## CONTEXT
## INPUTS        (uses {{variable}} placeholders)
## CONSTRAINTS
## EXPECTED OUTPUT
## VALIDATION CRITERIA
## EXAMPLE USAGE
```

## 6. Tests

`tests/unit/test_<area>.py` with `unittest`, no network, no keys, temp dirs only.
Tests that need an optional package use `@unittest.skipUnless(has("faiss"), ...)`.
`tests/selftest.py` runs every CLI command in section 4 against sample data and
then the unit, integration and example test suites, and prints PASS/FAIL/SKIP per check.
