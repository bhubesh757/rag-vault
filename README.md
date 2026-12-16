# rag-vault: RAG engineering skills and tools

Twelve [Claude skills](https://support.claude.com/en/articles/12512180-using-skills-in-claude)
plus a shared Python library (`ragkit`) that teach an AI coding agent how to
design, build, evaluate, secure and deploy Retrieval-Augmented Generation (RAG)
systems, and give it the tools to do the work. It also works with ChatGPT /
Codex agents through `AGENTS.md` and the adapter in `adapters/codex/`.

Every tool has `--help`, and every tool that calls a model has `--mock`, which
needs no API key and makes no network calls.

```mermaid
flowchart LR
    A[Requirements] --> B[rag-architecture-design]
    B --> C[rag-document-ingestion] --> D[rag-chunking-engineering] --> E[rag-embedding-engineering]
    E --> F[rag-vector-database] --> G[rag-retrieval-optimization] --> H[rag-prompt-engineering]
    G --> I[rag-graph-engineering]
    G --> J[rag-agentic-workflows]
    H --> K[rag-evaluation-benchmarking] --> L[rag-production-engineering]
    L --> M[rag-security-engineering]
```

## Try it in one minute

```bash
pip install -r requirements.txt                     # only pydantic
python3 tests/selftest.py                            # runs every tool, unit, integration and example test
python3 examples/pdf-knowledge-assistant/run.py --mock
python3 skills/rag-production-engineering/scripts/rag_pipeline.py \
    --docs shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
```

Optional backends (FAISS, Chroma, Qdrant, pgvector, Pinecone, Weaviate, Neo4j,
LangGraph, FastAPI, Redis, Ragas, DeepEval, sentence-transformers):
`pip install -r requirements-optional.txt`. Checks for packages you don't
have are skipped, and tools tell you the `pip install` line they need.

## Skills

| Skill | What it covers | Tools |
|---|---|---|
| [rag-architecture-design](skills/rag-architecture-design) | Requirements to pattern, Mermaid diagrams, store choice, cost | `rag_architect.py` |
| [rag-document-ingestion](skills/rag-document-ingestion) | PDF, DOCX, CSV, Excel, HTML, MD, JSON, URL, OCR, tables, dedup, versioning, incremental ingest, retries | `document_loader.py`, `document_parser.py`, `metadata_extractor.py`, `document_cleaner.py`, `deduplicator.py`, `ingest_pipeline.py` |
| [rag-chunking-engineering](skills/rag-chunking-engineering) | 10 strategies, visualisation, overlap and token analysis, strategy comparison | `chunking_engine.py`, `chunk_visualizer.py`, `token_analyzer.py`, `chunk_compare.py` |
| [rag-embedding-engineering](skills/rag-embedding-engineering) | OpenAI, Azure, Sentence Transformers, Hugging Face, caching, versioning | `embedding_generator.py`, `embedding_benchmark.py` |
| [rag-vector-database](skills/rag-vector-database) | Memory, FAISS, Chroma, Qdrant, pgvector, Pinecone, Weaviate, namespaces, backup | `vector_store.py`, `vectordb_benchmark.py` |
| [rag-retrieval-optimization](skills/rag-retrieval-optimization) | Dense, BM25, hybrid RRF, query rewriting, HyDE, reranking, context building, debugging | `retriever.py`, `hybrid_search.py`, `reranker.py`, `query_rewriter.py`, `context_builder.py`, `retrieval_debugger.py` |
| [rag-prompt-engineering](skills/rag-prompt-engineering) | 20 reusable prompts in 14 areas with variables | `prompt_render.py` |
| [rag-graph-engineering](skills/rag-graph-engineering) | Entities, relations, knowledge graph, Neo4j, multi-hop QA | `graph_builder.py`, `graph_query.py` |
| [rag-agentic-workflows](skills/rag-agentic-workflows) | LangGraph planner, research, rerank, reflect, human approval, checkpoints | `agentic_rag.py` |
| [rag-evaluation-benchmarking](skills/rag-evaluation-benchmarking) | Recall/Precision@K, MRR, nDCG, faithfulness, citations, hallucinations, latency, cost, gates | `rag_evaluator.py`, `rag_benchmark.py` |
| [rag-production-engineering](skills/rag-production-engineering) | FastAPI + SSE, API keys, tenants, cache, queue, metrics, Docker, K8s, CI, AWS, Azure | `rag_pipeline.py`, `rag_api.py`, `rag_monitor.py` |
| [rag-security-engineering](skills/rag-security-engineering) | Injection, poisoning, PII, secrets, ACL retrieval, tenant isolation, audit | `rag_security_scan.py`, `tenant_isolation_test.py` |

Full command list: [docs/TOOLS.md](docs/TOOLS.md). Architecture diagrams for
Basic, Advanced, Hybrid, Agentic, Graph, Multimodal, Hierarchical, Enterprise,
Streaming and Multi-tenant RAG: [docs/PATTERNS.md](docs/PATTERNS.md). Library
design and contract: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Example projects

| Example | Shows | Run |
|---|---|---|
| [pdf-knowledge-assistant](examples/pdf-knowledge-assistant) | PDF parse, chunk, embed, FAISS or memory store, cited answers | `python3 examples/pdf-knowledge-assistant/run.py --mock` |
| [enterprise-hybrid-rag](examples/enterprise-hybrid-rag) | Several sources, BM25 + vector, filters, reranking, FastAPI with API keys | `python3 examples/enterprise-hybrid-rag/run.py --mock` |
| [agentic-rag-langgraph](examples/agentic-rag-langgraph) | Planner, routed retrieval, reflection, verification, checkpointed approval | `python3 examples/agentic-rag-langgraph/run.py --mock` |
| [graph-rag](examples/graph-rag) | Knowledge graph, traversal, vector retrieval, multi-hop QA | `python3 examples/graph-rag/run.py --mock` |

## Install the skills for Claude

```bash
python3 install_skills.py list
python3 install_skills.py install all              # ~/.claude/skills
python3 install_skills.py install all --project    # ./.claude/skills
```

The installer copies `ragkit` into each skill (`scripts/vendor/`), so installed
tools run outside this repository. In Claude Code you can also add the
marketplace: `/plugin marketplace add bhubesh757/rag-vault`, then install
`rag-engineering`.

## Use with ChatGPT / Codex

Claude Skills and ChatGPT/Codex do not share a format. Codex reads
[AGENTS.md](AGENTS.md); `adapters/codex/` holds a skill index, ChatGPT custom
instructions and Codex prompts that point at the same SKILL.md files, prompts
and Python tools. See [docs/CODEX.md](docs/CODEX.md).

## Tests

```bash
python3 tests/selftest.py                                  # every CLI + all test suites
python3 -m unittest discover -s tests/unit -t .            # unit tests only
```

Tests use mock embedders and a mock LLM, so they need no keys. Set
`RAGKIT_OFFLINE=1` to keep library calls fully offline (the CLIs do this for
`--mock`). Never commit API keys: every secret comes from environment variables
(see the `.env.example` files).

## Known limitations

- The mock LLM is extractive: it answers from retrieved lines and cites them,
  but it is not a real model. Quality numbers from `--mock` runs test the
  plumbing, not answer quality.
- Chroma, Qdrant, pgvector, Pinecone, Weaviate, Neo4j, Redis, Ragas and
  DeepEval adapters are written to their client APIs but were only tested
  against mocks here; run the selftest with those packages and services before
  relying on them.
- The heuristic graph extractor handles common relation phrases; use an LLM
  extractor (`llm=`) for real documents.

## License

MIT
