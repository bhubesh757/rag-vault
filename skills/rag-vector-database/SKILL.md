---
name: rag-vector-database
description: Sets up, operates and benchmarks vector databases for RAG - FAISS, Chroma, Qdrant, pgvector (PostgreSQL), Pinecone, Weaviate and an in-memory store behind one interface - covering create/read/update/delete, metadata filters, namespaces and tenants, persistence, backup and recovery, index tuning and insert/search/recall benchmarks. Use when someone asks which vector database to use, how to index, upsert, delete, filter or namespace vectors, how to back up or restore an index, why filtered search returns too few results, or wants to benchmark vector stores. Includes vector_store.py and vectordb_benchmark.py.
---

# RAG vector database

The vector store holds your chunks, their vectors and the metadata that drives
filters, tenancy and citations. ragkit puts FAISS, Chroma, Qdrant, pgvector,
Pinecone, Weaviate and an in-memory store behind one `VectorStore` interface, so
you can prototype on `memory`, benchmark candidates, and switch with configuration.

## When to use

- Choosing a vector database or index type
- Indexing, updating and deleting chunks; keeping deletes in sync with sources
- Metadata filters (tenant, ACL, type, date) and namespaces per tenant or version
- Backup, restore and disaster recovery
- Benchmarking insert throughput, search latency and recall
- Filtered queries return fewer than k results, or results from the wrong tenant

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 6 and 9 for the vector store.

## Workflow

1. **Size it**: vectors x dims x 4 bytes, x 1.5-2 for HNSW, x replicas
   (see `rag-architecture-design/references/vector-db-comparison.md`).
2. **Pick candidates** with the decision table; prefer what the team already operates.
3. **Design the schema**: collection/namespace naming (include embedding model),
   payload fields, which fields get payload indexes, tenant isolation method.
4. **Prototype** on `memory` with `vector_store.py`, then the candidate backend.
5. **Benchmark** with `vectordb_benchmark.py` at your dimension and with your filter
   selectivity; compare recall against exact search, not only latency.
6. **Operate**: backups, restore drill, monitoring, re-index via new namespace + alias.

## The interface

```python
from ragkit.vectorstores import get_store

store = get_store("memory")                     # memory | faiss | chroma | qdrant | pgvector | pinecone | weaviate
store.upsert(chunks, vectors, namespace="acme")  # idempotent by chunk id
hits = store.search(qvec, k=5, filter={"tenant": "acme", "acl": ["hr", "all"]}, namespace="acme")
store.delete(["refund_policy#3"], namespace="acme")
store.delete_where({"doc_id": "refund_policy"}, namespace="acme")
store.count("acme"); store.save("runs/index"); store.load("runs/index")
```

Filter semantics: a dict of metadata equality; a list value means "any of"
(`{"acl": ["hr", "all"]}` matches chunks whose `acl` contains `hr` or `all`).
Namespaces are fully isolated: a search in one namespace never sees another.

## Decision table

| Situation | Backend | Notes |
|---|---|---|
| Tests, demos, < 100k chunks, single process | `memory` | Exact search, JSON persistence, zero dependencies |
| Batch/offline similarity, research, GPU | `faiss` | Fastest raw ANN; filtering and metadata are the app's job |
| Local prototype with persistence | `chroma` | Easy; limited scale-out |
| Self-hosted, heavy filters, 1M-500M vectors | `qdrant` | Filtered HNSW, payload indexes, snapshots |
| Postgres already in production, < 10-50M vectors | `pgvector` | SQL filters, transactions, RLS, one backup story |
| No ops team, managed SLA | `pinecone` | Namespaces, serverless; cost at scale |
| Native hybrid search, per-tenant shards | `weaviate` | BM25 + vector fusion, multi-tenancy built in |

## Tenancy and namespaces

| Method | Isolation | Use when |
|---|---|---|
| Mandatory `tenant` filter on a shared collection | Logical | Many small tenants; filter must be injected server-side |
| Namespace / partition per tenant | Strong logical | Default for SaaS |
| Collection per tenant | Physical | Large or regulated tenants, per-tenant backup/delete |

Whatever the method, the tenant comes from the authenticated identity and is
added by the server, never from the request body. Test it with the
`tenant_isolation_test.py` tool of the `rag-security-engineering` skill.

## Index tuning defaults

| Parameter | Default | Raise when | Cost |
|---|---|---|---|
| HNSW `M` | 16 | Recall < 0.95 at needed ef | RAM, build time |
| `ef_construct` | 128 | Recall plateau too low | Build time |
| `ef_search` | 64-128 | Recall vs exact < 0.95 | Query latency |
| Quantization | off until > 5M vectors | RAM is the bottleneck | Small recall loss, rescoring |
| Payload indexes | tenant, doc_id, type, date | A field is used in filters | Write cost, RAM |

## Backup and recovery

- ragkit: `vector_store.py ... backup FILE` / `restore FILE` (uses `ragkit.vectorstores.ops.backup/restore`):
  a portable JSON export of chunks, vectors, metadata and namespaces.
- Engine-native: Qdrant snapshots, `pg_dump`/PITR for pgvector, Weaviate backup
  module, Pinecone collections/backups.
- Keep the ingestion manifest with the backup: it lets you rebuild from sources if needed.
- Restore drill: restore to a scratch namespace, run the evaluation set, compare counts.
- RPO/RTO: write them down; re-embedding from scratch is the slowest recovery path.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Filtered query returns < k results | Post-filtering after ANN | Engine with filtered HNSW, payload index, higher ef |
| Deleted document still retrieved | Delete not propagated / soft delete | `delete_where({"doc_id": ...})` from the manifest's removed list |
| Duplicate chunks | Random ids on upsert | Stable ids `doc_id#index`; upsert is then idempotent |
| Recall fell after growth | ef/M tuned for a smaller index | Re-benchmark recall vs exact; raise ef_search |
| Results from another tenant | Tenant taken from request or missing filter | Server-side tenant injection; isolation test in CI |
| Dimension error | Mixed embedding models | New namespace per model (see `rag-embedding-engineering`) |
| Slow cold start | Index loaded from disk on first query | Warm-up queries, keep replicas hot |

## Tools

Run from this skill's folder. `memory` needs no packages; other backends print
the `pip install` line (exit 3) when their client is missing.

```bash
# Index a folder (load, chunk, mock-embed, upsert), then search, count, delete
python3 scripts/vector_store.py --backend memory --path runs/index.json index ../../shared/sample_corpus
python3 scripts/vector_store.py --backend memory --path runs/index.json search "refund window"
python3 scripts/vector_store.py --backend memory --path runs/index.json search "refund window" --filter tenant=acme --namespace default
python3 scripts/vector_store.py --backend memory --path runs/index.json count
python3 scripts/vector_store.py --backend memory --path runs/index.json delete DOC#0

# Backup and restore
python3 scripts/vector_store.py --backend memory --path runs/index.json backup runs/backup.json
python3 scripts/vector_store.py --backend memory --path runs/restored.json restore runs/backup.json

# Benchmark: insert/s, p50/p95 search latency, recall vs exact search
python3 scripts/vectordb_benchmark.py --backends memory --n 2000 --dim 128 --k 10
python3 scripts/vectordb_benchmark.py --backends memory,faiss,chroma,qdrant --n 2000 --dim 128 --k 10
```

Connection settings come from environment variables: `PG_DSN`, `PINECONE_API_KEY`,
`WEAVIATE_URL`, `WEAVIATE_API_KEY`. Never put them in config files.

Prompt: `vector-database.select-vector-database`.

## Connections

- Vector dimension, model metadata and migrations: `rag-embedding-engineering`.
- Deletes and versions come from the manifest in `rag-document-ingestion`.
- Dense + BM25 hybrid on top of the store: `rag-retrieval-optimization`.
- Tenant isolation tests and ACL filters: `rag-security-engineering`.
- Choosing a store as part of the overall design: `rag-architecture-design`.

## Example prompts

- "Should we use pgvector or Qdrant for 20 million chunks with tenant and date filters?"
- "Index this folder into a local store and let me search it with a tenant filter."
- "Back up our index and prove we can restore it."
- "Benchmark FAISS, Chroma and Qdrant at 768 dimensions and show recall vs exact search."
- "Our filtered searches return only 2 results when we ask for 10. Why?"

## Further reading

- [references/backends.md](references/backends.md) - per-backend setup, connection variables, namespace mapping and native backup commands
- `rag-architecture-design/references/vector-db-comparison.md` - feature comparison and sizing
