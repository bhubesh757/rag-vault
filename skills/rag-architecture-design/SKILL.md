---
name: rag-architecture-design
description: Designs retrieval-augmented generation (RAG) systems before any code is written - gathers requirements, picks a pattern (basic, advanced, hybrid, agentic, graph, multimodal, hierarchical, enterprise, streaming, multi-tenant), draws Mermaid architecture diagrams, compares vector databases and retrieval strategies, sizes storage and QPS, plans scalability and high availability, and estimates cost. Use when someone asks to design, architect, plan, scope or review a RAG system, chatbot over documents, knowledge assistant or semantic search service, asks which RAG pattern or vector database to use, or wants a cost or capacity estimate. Includes rag_architect.py (recommend, diagram, estimate).
---

# RAG architecture design

Design first, code second. Most failed RAG projects picked a framework and a
vector database on day one and discovered the real requirements (permissions,
freshness, exact-match queries, multi-hop questions, cost) in production. This
skill makes the requirements drive the pattern, and the pattern drive the code.

## When to use

- A new RAG system, document chatbot, knowledge assistant or semantic search service
- Choosing a RAG pattern, vector database, retrieval strategy or LLM
- Reviewing an existing RAG design before scaling it (more data, tenants, regions)
- Estimating storage, QPS, latency and monthly cost
- Explaining a RAG design to stakeholders with a diagram

Not for tuning one stage of a working system: go straight to the stage skill
(see [Connections](#connections)).

## The design-before-code flow (mandatory)

Follow these twelve steps in order. Do not write implementation code before
step 8 is agreed with the user. If the user asks for code immediately, do steps
1-7 briefly (a few lines each), state assumptions, then continue.

1. **Understand requirements** - fill `references/requirements-template.json`
   (corpus, formats, query volume, latency, freshness, tenants, ACLs, compliance,
   budget, cloud). Ask only for what you cannot assume; write assumptions down.
2. **Identify the pattern** - use the decision table below; pick the simplest
   pattern that meets every hard requirement. Run `rag_architect.py recommend`.
3. **Draw the Mermaid diagram** - ingestion path and query path, stores as
   cylinders. Start from `rag_architect.py diagram --pattern <p>`.
4. **Explain the components** - one line each: responsibility, technology, the
   ragkit module that implements or prototypes it.
5. **Describe the data flow** - numbered steps for ingest and for query.
6. **Choose technologies** - chunking, embedding model, vector DB, retrieval mode,
   reranker, LLM, cache, queue, observability; one justification each.
7. **State trade-offs** - at least five, each with the trigger to revisit it.
8. **Define the implementation structure** - repo layout and module boundaries
   (see [Implementation structure](#implementation-structure)).
9. **Implement modules** - in dependency order: ingestion -> chunking ->
   embeddings -> store -> retrieval -> generation -> API.
10. **Write tests** - unit tests per module in mock mode; a tenant-isolation test
    if there is more than one tenant.
11. **Evaluate** - labelled dataset, Recall@k, faithfulness, citation correctness,
    latency and cost per query, with thresholds (skill `rag-evaluation-benchmarking`).
12. **Production improvements** - caching, streaming, monitoring, CI gate,
    security review (skills `rag-production-engineering`, `rag-security-engineering`).

```mermaid
flowchart LR
    R[1 Requirements] --> P[2 Pattern] --> D[3 Diagram] --> C[4 Components]
    C --> F[5 Data flow] --> T[6 Technology] --> X[7 Trade-offs]
    X --> S[8 Structure] --> M[9 Modules] --> Q[10 Tests]
    Q --> E[11 Evaluate] --> PR[12 Production]
    E -->|"metrics below target"| T
```

## Choosing a pattern

Full diagrams, components, data flow and trade-offs for every pattern:
[references/patterns.md](references/patterns.md). Summary:
[docs/PATTERNS.md](../../docs/PATTERNS.md).

| If the requirements say... | Pattern | Why |
|---|---|---|
| Prototype, < 10k chunks, one team, plain prose | **Basic** | Embed, top-k, answer. Ship in days, measure, then improve |
| Real users, accuracy matters, long documents | **Advanced** | Query rewrite, reranking, context building, citations |
| Codes, ids, names, acronyms, error messages in queries | **Hybrid** | BM25 catches exact terms embeddings miss; fuse with RRF |
| Multi-step questions, comparisons, tool use, research | **Agentic** | Plan, retrieve iteratively, verify; costs latency |
| "Who/what is connected to...", multi-hop over entities | **Graph** | Relations carry the answer; vector search alone cannot join |
| Scanned pages, images, diagrams, tables as images | **Multimodal** | OCR or vision embeddings; keep page images for citations |
| Very long documents, books, manuals, legal codes | **Hierarchical** | Summaries route to sections, sections to chunks |
| SSO, ACLs, audit, compliance, many sources | **Enterprise** | ACL-aware retrieval, audit log, governance |
| Chat UI, live data, low time-to-first-token | **Streaming** | SSE token streaming; incremental index updates |
| SaaS with many customers sharing one deployment | **Multi-tenant** | Namespace or tenant filter enforced by the store |

Patterns compose: an enterprise system is usually Advanced + Hybrid + Enterprise
controls; a SaaS product is Advanced + Multi-tenant + Streaming. Name the base
pattern and the add-ons.

## Default technology choices

| Decision | Default | Change it when |
|---|---|---|
| Chunking | Structure-aware (markdown/headings), 300-600 tokens, 10% overlap | Q&A over short facts (smaller), narrative docs (parent-child) |
| Embeddings | A hosted small model (1536 dims) or bge/e5 self-hosted (768-1024) | Data residency, multilingual, cost at > 50M chunks |
| Vector DB | pgvector if Postgres exists; Qdrant otherwise | > 50M vectors, heavy filtering, managed-only teams (see comparison) |
| Retrieval | Hybrid BM25 + dense, RRF, 30-50 candidates | Pure prose corpus with no exact terms (dense only) |
| Reranker | Cross-encoder on 30-50 candidates, keep 5-8 | Tight latency on CPU (lexical or none) |
| Context | 2-4k tokens, labelled `[chunk_id]`, dedupe, strongest first | Long-form answers |
| LLM | Small/fast model for answers, bigger model only for hard routes | Measured quality gap on the eval set |
| Access control | Filter by tenant + ACL groups inside the search call | Never filter after generation |
| Cache | Response cache keyed on tenant + normalised question + index version | Low repeat rate (< 5%) |
| Evaluation gate | Recall@5, faithfulness, citation correctness, p95 latency in CI | Never remove it |

Vector database details: [references/vector-db-comparison.md](references/vector-db-comparison.md).
Cost formulas and price assumptions: [references/cost-estimation.md](references/cost-estimation.md).

## Capacity, scalability and HA checklist

- **Sizing**: chunks = docs x pages x chunks/page; vectors bytes = chunks x dim x 4;
  index RAM about 1.5-2x that for HNSW; add replicas.
- **Load**: peak QPS = queries/day / 86,400 x peak factor (default 5).
- **Latency budget** (p95, typical): rewrite 0-300 ms, retrieve 50-150 ms,
  rerank 100-300 ms, LLM 1-4 s. Stream to cut time-to-first-token.
- **Scale out**: stateless API pods behind a load balancer; ingestion workers on a
  queue; vector DB replicas for reads, shards for size.
- **HA**: at least 2 replicas of API and vector DB across zones; backups with a
  tested restore; LLM provider fallback (second region or model); circuit breaker
  and timeouts on every external call.
- **Freshness**: incremental ingest with a manifest; deletes propagate to the index.

## Failure modes

| Symptom | Likely design cause | Fix |
|---|---|---|
| Good demo, bad production answers | Basic pattern on messy real data | Move to Advanced + Hybrid, add evaluation |
| Exact codes or names not found | Dense-only retrieval | Hybrid search |
| Users see documents they should not | Post-generation filtering or tenant in request body | Filter inside retrieval with identity-derived filters |
| Cost grows faster than traffic | Large contexts, big model for every query, no cache | Rerank and cut k, route models, cache |
| Stale answers after updates | Full re-index jobs, no manifest | Incremental ingest with change detection |
| Multi-hop questions fail | Pattern cannot join facts across documents | Graph or Agentic add-on |
| Nobody knows if a change helped | No labelled dataset | Build the eval set before tuning |

## Implementation structure

```
my-rag/
├── config/            rag.json (RAGConfig: chunking, embedding, store, retrieval, generation)
├── ingest/            loaders, cleaning, dedupe, manifest       -> ragkit.ingestion
├── index/             chunking, embedding, vector store         -> ragkit.chunking/embeddings/vectorstores
├── retrieve/          hybrid, rerank, context                   -> ragkit.retrieval
├── generate/          prompts, LLM client, citations            -> ragkit.llm, ragkit.prompts
├── api/               FastAPI app, auth, tenancy, cache         -> ragkit.serving
├── eval/              dataset.jsonl, thresholds.json            -> ragkit.evaluation
└── tests/             unit tests in mock mode, isolation test
```

## Tools

Run from this skill's folder. `rag_architect.py` uses ragkit and needs no API key.

```bash
# 1. Recommend a pattern, components, store, Mermaid diagram and cost from requirements
python3 scripts/rag_architect.py recommend --requirements references/requirements-template.json
python3 scripts/rag_architect.py recommend --requirements references/requirements-template.json --json

# 2. Print the Mermaid diagram of any pattern
python3 scripts/rag_architect.py diagram --pattern hybrid
python3 scripts/rag_architect.py diagram --pattern multi-tenant

# 3. Storage, QPS and cost estimate
python3 scripts/rag_architect.py estimate --docs 50000 --avg-pages 12 --queries-per-day 20000
```

Patterns accepted by `diagram`: `basic`, `advanced`, `hybrid`, `agentic`, `graph`,
`multimodal`, `hierarchical`, `enterprise`, `streaming`, `multi-tenant`.

The requirements file format is
[references/requirements-template.json](references/requirements-template.json).
Copy it, edit the values, and pass it with `--requirements`.

The matching prompt for a full written design is `architecture.design-rag-system`:

```bash
P=../rag-prompt-engineering/scripts   # prompt_render.py belongs to rag-prompt-engineering
python3 $P/prompt_render.py render architecture.design-rag-system \
  --var document_count=50000 --var document_formats="PDF, DOCX" --var queries_per_day=20000 \
  --var cloud_provider=AWS --var vector_database=undecided --var llm_provider=OpenAI
```

## Connections

| Next step | Skill |
|---|---|
| Load, parse, clean, dedupe, version documents | `rag-document-ingestion` |
| Pick and test the chunking strategy | `rag-chunking-engineering` |
| Choose and benchmark embedding models | `rag-embedding-engineering` |
| Set up and benchmark the vector store | `rag-vector-database` |
| Hybrid search, rewriting, reranking, context | `rag-retrieval-optimization` |
| Answer prompts, citations, prompt library | `rag-prompt-engineering` |
| Graph RAG and multi-hop | `rag-graph-engineering` |
| Planning, verification, human review | `rag-agentic-workflows` |
| Metrics, datasets, regression gate | `rag-evaluation-benchmarking` |
| API, caching, monitoring, deployment | `rag-production-engineering` |
| Threat model, ACLs, tenant isolation | `rag-security-engineering` |

## Example prompts

- "Design a RAG system for 200k PDFs and Confluence pages, 30k questions a day, on Azure, with per-department access control."
- "We have Postgres already. Do we need a separate vector database for 5 million chunks?"
- "Draw the architecture for a multi-tenant RAG SaaS and estimate the monthly cost."
- "Which RAG pattern fits questions like 'which suppliers affect products owned by team X'?"
- "Review this RAG design and tell me what breaks at 10x traffic."

## Further reading

- [references/patterns.md](references/patterns.md) - ten patterns with diagrams, components, data flow and trade-offs
- [references/vector-db-comparison.md](references/vector-db-comparison.md) - FAISS, Chroma, Qdrant, pgvector, Pinecone, Weaviate
- [references/cost-estimation.md](references/cost-estimation.md) - formulas, worked example, cost levers
- [references/requirements-template.json](references/requirements-template.json) - input for `recommend`
- `docs/ARCHITECTURE.md` in the repository - the ragkit module map
