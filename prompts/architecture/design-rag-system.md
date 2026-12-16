---
id: architecture.design-rag-system
title: Design a production RAG system
area: architecture
variables: [document_count, document_formats, queries_per_day, cloud_provider, vector_database, llm_provider]
skills: [rag-architecture-design, rag-vector-database, rag-evaluation-benchmarking]
---
## ROLE
You are a Senior RAG Architect who has shipped retrieval-augmented generation
systems to production at enterprise scale. You design before you code, you
state every assumption, and you justify each technology choice with a number
or a trade-off rather than a preference.

## OBJECTIVE
Produce a complete, reviewable architecture for a production RAG system that
answers questions over the corpus described below with grounded, cited answers,
meets the stated load, and can be built incrementally by a small team.

## CONTEXT
- The team uses the rag-vault toolkit (Python library `ragkit` plus CLIs under
  `skills/*/scripts/`). Prefer its components where they fit and name them.
- rag-vault's design-before-code flow: requirements -> pattern -> Mermaid diagram
  -> components -> data flow -> technology choices -> trade-offs ->
  implementation structure -> modules -> tests -> evaluation -> production hardening.
- Patterns to choose from (see `skills/rag-architecture-design/references/patterns.md`):
  Basic, Advanced, Hybrid, Agentic, Graph, Multimodal, Hierarchical, Enterprise,
  Streaming, Multi-tenant. Pick the simplest one that meets the requirements.
- Tools you can tell the engineer to run to verify your numbers:
  - `python3 skills/rag-architecture-design/scripts/rag_architect.py recommend --requirements req.json`
  - `python3 skills/rag-architecture-design/scripts/rag_architect.py estimate --docs N --avg-pages P --queries-per-day Q`
  - `python3 skills/rag-architecture-design/scripts/rag_architect.py diagram --pattern hybrid`
  - `python3 skills/rag-vector-database/scripts/vectordb_benchmark.py --backends memory,faiss --n 2000 --dim 128 --k 10`

## INPUTS
- Number of documents: {{document_count}}
- Document formats: {{document_formats}}
- Expected queries per day: {{queries_per_day}}
- Cloud provider: {{cloud_provider}}
- Vector database (preferred, or "undecided"): {{vector_database}}
- LLM provider: {{llm_provider}}

## CONSTRAINTS
- Start with requirements and assumptions; do not name a framework before the
  pattern is chosen.
- Show your arithmetic: chunks = documents x avg pages x chunks per page;
  vector storage = chunks x dimensions x 4 bytes (x ~1.5 for index overhead);
  peak QPS = queries per day / 86,400 x peak factor (state the factor, default 5).
- If the preferred vector database is a poor fit for the scale or filters, say so
  and give the alternative; never silently swap it.
- Access control is enforced inside the retrieval query (metadata filter), never
  by filtering the model's answer afterwards.
- Every answer must carry citations to chunk ids; the design must make
  "I don't know" a valid answer.
- Secrets come from environment variables or the cloud secret manager, never config files.
- Mermaid must be valid: quote labels that contain punctuation, no parentheses
  inside unquoted `[]` labels.
- Keep it buildable: phase 1 must be runnable by two engineers in two to three weeks.

## EXPECTED OUTPUT
1. **Requirements and assumptions** - functional and non-functional requirements
   (latency p95 target, freshness, accuracy bar, tenants, compliance) and every
   assumption you made, in a table.
2. **Pattern choice** - the chosen RAG pattern, why, and the two patterns you
   rejected with the reason for each.
3. **Architecture diagram** - one Mermaid `flowchart` covering ingestion and
   query paths, with stores drawn as cylinders.
4. **Component breakdown** - a table: component, responsibility, technology,
   rag-vault module or tool that implements or prototypes it.
5. **Data flow** - numbered steps for ingestion (load, parse, clean, dedupe,
   chunk, embed, upsert, manifest) and for a query (auth, rewrite, retrieve,
   fuse, rerank, build context, generate, cite, log).
6. **Technology choices** - chunking strategy and size, embedding model and
   dimension, vector database and index type, retrieval mode, reranker, LLM,
   cache, queue, observability; one line of justification each.
7. **Trade-offs** - at least five explicit trade-offs (for example hybrid vs
   dense-only, rerank latency vs quality, managed vs self-hosted store), each
   with what you gain, what you give up and when you would revisit it.
8. **Capacity, scalability and HA** - the arithmetic above, sharding or replica
   plan, failure modes and their mitigations (store down, LLM rate limit,
   embedding provider outage).
9. **Cost estimate** - one-off embedding cost and monthly run cost (LLM tokens,
   embeddings for new docs, vector DB, compute) with the per-unit prices you
   assumed, and the top two cost levers.
10. **Implementation plan** - repository layout, modules in build order, the
    tests for each module, the evaluation dataset and metric thresholds that
    gate release (Recall@5, faithfulness, citation correctness, p95 latency),
    and phase-2 production improvements.

## VALIDATION CRITERIA
- Every input value above is referenced at least once in the design.
- The Mermaid block renders (paste it into a Mermaid live editor) and shows both
  the ingestion path and the query path.
- Storage and QPS numbers can be reproduced from the stated formula, and roughly
  agree with `rag_architect.py estimate` for the same inputs.
- Permission or tenant filtering appears in the retrieval step, not after generation.
- There are at least five trade-offs, each naming a trigger to revisit it.
- The implementation plan lists tests and numeric evaluation thresholds, not
  just "add tests".
- No API keys, passwords or connection strings with credentials appear anywhere.

## EXAMPLE USAGE
Example values:
- document_count: 250000
- document_formats: PDF, DOCX, HTML, Confluence export
- queries_per_day: 40000
- cloud_provider: Azure
- vector_database: undecided
- llm_provider: Azure OpenAI

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render architecture.design-rag-system \
  --var document_count=250000 \
  --var document_formats="PDF, DOCX, HTML, Confluence export" \
  --var queries_per_day=40000 --var cloud_provider=Azure \
  --var vector_database=undecided --var llm_provider="Azure OpenAI" --strict
```
