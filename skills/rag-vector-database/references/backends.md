# Backend notes

How each ragkit backend maps the common `VectorStore` concepts. Install only what
you use (`requirements-optional.txt`). Credentials come from environment variables.

| Backend | Package | Namespace maps to | Filter maps to | Persistence |
|---|---|---|---|---|
| `memory` | none (numpy optional) | separate dict per namespace | Python equality / any-of | JSON via `save`/`load` |
| `faiss` | `faiss-cpu` | one index per namespace | applied in Python on over-fetched candidates | index file + JSON metadata |
| `chroma` | `chromadb` | collection per namespace | `where` clause (`$eq`, `$in`) | persistent client directory |
| `qdrant` | `qdrant-client` | collection per namespace (or payload partition) | `Filter(must=[FieldCondition...])` with `MatchAny` for lists | server storage / local mode path; snapshots |
| `pgvector` | `psycopg[binary]`, `pgvector` | `namespace` column (+ partition or RLS) | SQL `WHERE`, `= ANY(...)` | PostgreSQL |
| `pinecone` | `pinecone` | Pinecone namespace | metadata filter (`$eq`, `$in`) | managed |
| `weaviate` | `weaviate-client` | tenant (multi-tenancy) or collection | `Filter.by_property(...)` | server; backup module |

## Environment variables

| Variable | Used by |
|---|---|
| `PG_DSN` | pgvector, e.g. `postgresql://user@host:5432/rag` (password via `PGPASSWORD` or a secret manager, not in the DSN in files) |
| `PINECONE_API_KEY` | pinecone |
| `WEAVIATE_URL`, `WEAVIATE_API_KEY` | weaviate |
| `REDIS_URL` | not a vector store here; used by the serving cache and queue |

## FAISS caveat

FAISS has no metadata or filtering. The ragkit adapter keeps metadata alongside the
index and filters candidates after an over-fetch, so selective filters (one tenant
of hundreds) can return fewer than k results. Use one index per tenant/namespace,
or a different backend, when filters are selective.

## pgvector checklist

```sql
CREATE EXTENSION IF NOT EXISTS vector;
-- one table, namespace column, HNSW index on the embedding, b-tree on filter columns
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);
CREATE INDEX ON chunks (namespace, tenant);
SET hnsw.ef_search = 100;
```

Row-level security on `tenant` adds a database-enforced isolation layer on top of
the application filter.

## Qdrant checklist

- Create payload indexes for `tenant`, `doc_id`, `acl` before bulk loading.
- Use collection aliases for blue/green re-indexing.
- Snapshots per collection for backup; test restore on a scratch instance.

## Native backup commands (reference)

| Backend | Backup | Restore |
|---|---|---|
| memory / any ragkit backend | `vector_store.py --backend B --path P backup FILE` | `vector_store.py --backend B --path P restore FILE` |
| pgvector | `pg_dump -Fc rag > rag.dump` | `pg_restore -d rag rag.dump` |
| Qdrant | snapshots API (`POST /collections/{name}/snapshots`) | upload/recover snapshot |
| Chroma | copy the persist directory while stopped | copy back |
| Weaviate | backup module to S3/GCS/Azure/filesystem | restore endpoint |
| Pinecone | collections / backups (plan-dependent) | create index from backup |
