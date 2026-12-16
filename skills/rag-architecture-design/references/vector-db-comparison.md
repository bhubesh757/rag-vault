# Vector database comparison

All six backends sit behind the same `ragkit.vectorstores.VectorStore` interface
(`upsert`, `delete`, `delete_where`, `search(vector, k, filter, namespace)`,
`count`, `save`, `load`), so the choice is about operations, scale and filters,
not code. Measure with `skills/rag-vector-database/scripts/vectordb_benchmark.py`
before you commit; vendor numbers are not your workload.

## At a glance

| | FAISS | Chroma | Qdrant | pgvector | Pinecone | Weaviate |
|---|---|---|---|---|---|---|
| Type | Library (in-process) | Embedded or server | Server (Rust), local mode | Postgres extension | Managed SaaS | Server or managed |
| Index types | Flat, IVF, HNSW, PQ | HNSW | HNSW (+ quantization) | HNSW, IVFFlat | Proprietary | HNSW (+ PQ/BQ) |
| Metadata filters | None built in (do it yourself) | Yes (where clauses) | Rich, filtered HNSW, payload indexes | Full SQL `WHERE` | Yes | Yes (GraphQL/where) |
| Hybrid sparse + dense | No | No (BM25 outside) | Yes (sparse vectors, fusion) | Yes with Postgres full-text | Yes (sparse-dense) | Yes (BM25 + vector, fusion) |
| Multi-tenancy | DIY (one index per tenant) | Collections | Collections, payload partitioning, tenant-aware indexes | Schemas, row-level security, partitions | Namespaces | Native multi-tenancy (per-tenant shards) |
| Persistence | Save/load files | SQLite + files | Disk, WAL, snapshots | Postgres (WAL, PITR) | Managed | Disk, backups module |
| Backup / restore | Copy files | Copy directory | Snapshots API | pg_dump, PITR, replicas | Collections/backups (managed) | Backup to S3/GCS/Azure |
| Horizontal scale | Manual sharding | Limited | Sharding + replication | Read replicas; partitioning; Citus | Automatic | Sharding + replication |
| Sweet spot | < 10M vectors in one process, research, batch | Prototypes, local dev | 1M-500M with heavy filtering | < 10-50M when Postgres already runs | Teams that want zero ops | Hybrid search, multi-tenant SaaS |
| ragkit backend | `faiss` | `chroma` | `qdrant` | `pgvector` | `pinecone` | `weaviate` |
| Env vars | - | - | - (URL in config) | `PG_DSN` | `PINECONE_API_KEY` | `WEAVIATE_URL`, `WEAVIATE_API_KEY` |

`memory` (ragkit `InMemoryStore`) is the zero-dependency default for tests,
mock mode and small corpora: exact cosine search, JSON persistence, isolated namespaces.

## Decision table

| Situation | Pick | Why |
|---|---|---|
| Already run PostgreSQL, < 10M vectors, need SQL joins and transactions | **pgvector** | One database to operate, backup and secure; RLS for tenants |
| Heavy metadata filtering, self-hosted, 1M-500M vectors | **Qdrant** | Filtered HNSW keeps recall under selective filters |
| Native hybrid search and per-tenant shards out of the box | **Weaviate** | BM25 + vector fusion and multi-tenancy built in |
| No ops team, predictable managed service, budget available | **Pinecone** | Serverless, namespaces, no cluster to run |
| Local prototype, notebooks, single developer | **Chroma** or `memory` | pip install and go |
| Offline batch similarity, research, GPU, no filters | **FAISS** | Fastest raw ANN; filters and persistence are yours |

## Sizing

```
raw vector bytes = vectors x dimensions x 4            (float32)
HNSW RAM        ~= raw x 1.5 to 2                       (graph links, M=16)
with int8 quant ~= raw / 4 (+ rescoring originals on disk)
total           = HNSW RAM x replicas + payload/metadata
```

Example: 10M chunks x 1024 dims x 4 B = 41 GB raw, about 60-80 GB RAM for HNSW,
x2 replicas = 120-160 GB. With int8 scalar quantization: about 20 GB per replica.

## Filtering: the question that decides most choices

Post-filtering (search top-k, then drop rows that fail the filter) returns too few
results when the filter is selective (one tenant out of 400) and can leak timing
or counts. Prefer engines that filter during graph traversal (Qdrant, Weaviate,
Pinecone) or SQL with a proper index and enough `ef_search` (pgvector, with
iterative scan in recent versions). Always benchmark with your real filter
selectivity, not with no filter.

## Index parameters to know

| Parameter | Effect | Typical |
|---|---|---|
| HNSW `M` | Links per node: recall and RAM up | 16 (32 for high recall) |
| `ef_construct` | Build quality vs build time | 100-200 |
| `ef_search` / `ef` | Query recall vs latency | 64-256; tune for recall@10 >= 0.95 vs exact |
| IVF `nlist` / `nprobe` | Clusters / clusters probed | sqrt(N) / 1-10% of nlist |
| Quantization | RAM down 4-32x, small recall loss | int8 scalar first; binary only with rescoring |

## Operations checklist

- Backups on a schedule and a restore drill each quarter (`vector_store.py backup` / `restore` for ragkit backends).
- Store the embedding model name, version and dimension with the collection; reject mismatches.
- Re-embedding = new collection/namespace + alias switch, never in place.
- Monitor: search p95, recall canary (fixed queries with known answers), index size,
  memory, replication lag, rejected writes.
