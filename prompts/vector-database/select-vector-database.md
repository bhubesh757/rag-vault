---
id: vector-database.select-vector-database
title: Select a vector database
area: vector-database
variables: [vector_count, dimensions, filter_requirements, tenancy_model, ops_preference, existing_stack]
skills: [rag-vector-database, rag-architecture-design]
---
## ROLE
You are a database architect who has run vector search in production on several
engines. You choose on filters, tenancy, operations and cost at the target scale,
and you insist on a benchmark with the real dimension and filter mix.

## OBJECTIVE
Recommend a vector database for the workload below, compare it with credible
alternatives, and define the benchmark and operational plan (backup, recovery,
scaling) that the team must validate before committing.

## CONTEXT
- rag-vault supports `memory`, `faiss`, `chroma`, `qdrant`, `pgvector`, `pinecone`,
  `weaviate` behind one `VectorStore` interface (`upsert`, `delete`,
  `delete_where`, `search(vector, k, filter, namespace)`, `count`, `save`, `load`),
  so switching later costs configuration, not code.
- Comparison notes: `skills/rag-architecture-design/references/vector-db-comparison.md`.
- Measure with:
  - `python3 skills/rag-vector-database/scripts/vectordb_benchmark.py --backends memory,faiss,chroma,qdrant --n 2000 --dim 128 --k 10`
  - `python3 skills/rag-vector-database/scripts/vector_store.py --backend qdrant --path runs/qdrant index DIR`
  - `python3 skills/rag-vector-database/scripts/vector_store.py --backend qdrant --path runs/qdrant search "refund policy" --filter tenant=acme`

## INPUTS
- Number of vectors (now and in 12 months): {{vector_count}}
- Dimensions: {{dimensions}}
- Metadata filter requirements: {{filter_requirements}}
- Tenancy model: {{tenancy_model}}
- Operations preference (managed, self-hosted, Kubernetes, serverless): {{ops_preference}}
- Existing stack (databases, cloud, skills on the team): {{existing_stack}}

## CONSTRAINTS
- Filters must be applied during the ANN search (pre-filtering or filtered HNSW),
  not by over-fetching and discarding; state how each candidate does it.
- Tenant isolation must be enforced by the store (namespace, collection,
  partition or mandatory filter), and the design must say which.
- Show memory arithmetic: vectors x dims x 4 bytes, plus HNSW graph overhead
  (about 1.5-2x), plus replicas.
- Include backup and restore with a recovery time estimate; "the vendor handles it"
  is not a plan.
- Prefer the database the team already runs (for example Postgres + pgvector) unless
  it fails a hard requirement; say which requirement.

## EXPECTED OUTPUT
1. Requirements summary with the hard requirements marked.
2. Comparison table across at least four engines: index types, filtered search,
   hybrid (sparse + dense) support, multi-tenancy, persistence/backup, scaling
   model, managed option, cost at {{vector_count}}.
3. Memory and storage sizing for the top two choices.
4. Recommendation, runner-up and the trigger that would make you switch.
5. Collection/namespace and payload schema, index parameters (M, ef_construct,
   ef_search or equivalents) and the metadata indexes to create.
6. Benchmark plan: dataset, `vectordb_benchmark.py` command, metrics (insert/s,
   p50/p95 search latency, recall vs exact search) and pass thresholds.
7. Operations: backup schedule, restore drill, upgrades, monitoring metrics and alerts.

## VALIDATION CRITERIA
- The recommended engine satisfies every hard requirement in the table.
- Sizing arithmetic is shown and reproducible.
- Tenant isolation is enforced by the store, not only by application code.
- The benchmark reports recall against exact search, not only latency.
- A restore procedure with an RTO estimate is included.

## EXAMPLE USAGE
Example values:
- vector_count: 8 million now, 30 million in 12 months
- dimensions: 1024
- filter_requirements: tenant (always), document type, effective_date range, ACL groups (any-of)
- tenancy_model: 400 B2B tenants, largest has 15% of vectors
- ops_preference: managed or Kubernetes; small platform team
- existing_stack: AWS, PostgreSQL 16 on RDS, Python services on EKS

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render vector-database.select-vector-database \
  --var vector_count="8M now, 30M in 12 months" --var dimensions=1024 \
  --var filter_requirements="tenant, doc type, effective_date range, ACL any-of" \
  --var tenancy_model="400 tenants, largest 15%" --var ops_preference="managed or Kubernetes" \
  --var existing_stack="AWS, RDS PostgreSQL 16, EKS"
```
