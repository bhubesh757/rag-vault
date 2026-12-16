# Serving and scaling a RAG API

## API design

- Version in the path (`/v1/...`); add fields, never change their meaning.
- Request body for `/v1/query`: `question` (required, max length enforced),
  `filter` (optional, can only narrow; tenant and ACL keys are overwritten by the
  server), `k` (capped), `stream` not needed (separate route), `history` (optional).
- Response: `answer`, `citations` (chunk_id, source, quote), `usage`
  (input/output tokens, cost), `latency_ms`, `request_id`, `index_version`.
- Errors: one JSON shape, `{"error": {"code": "...", "message": "...", "request_id": "..."}}`;
  400 bad input, 401 missing or wrong key, 403 forbidden, 413 too large,
  429 rate limited (with `Retry-After`), 503 dependency down.
- SSE events for `/v1/query/stream`: `sources` (list of citations) first,
  `token` events, then `done` with usage and latency; `error` event on failure.
  Send a comment line (`: keep-alive`) every 15 s.

## Identity and multi-tenancy

```mermaid
flowchart LR
    REQ[Request with X-API-Key or Bearer token] --> V[Verify key or JWT]
    V --> ID["Identity: tenant, groups, scopes"]
    ID --> F["filter_for_user(groups, tenant)"]
    F --> R[Every retriever and cache lookup]
    ID --> RL[Per-tenant rate limit and budget]
    ID --> LOG[Logs and audit with tenant]
```

- Map credentials to identity server-side: `RAG_API_KEYS` for service keys,
  OIDC/JWT claims (tenant, groups) for users. Rotate keys; store only hashes when
  keys are issued by your service.
- The filter from `ragkit.security.acl.filter_for_user` overrides any tenant in
  the request and can only narrow ACL groups.
- Namespaces per tenant in the vector store; the tenant filter stays on as a
  second guard. Test with `tenant_isolation_test.py` (`rag-security-engineering`).
- Tenant lifecycle: onboarding creates the namespace and keys; offboarding
  deletes vectors, cache entries, raw documents and keys, and records it in the audit log.

## Caching

| Layer | Key | TTL | Notes |
|---|---|---|---|
| Embedding cache | model name + version + sha256(text) | none (content-addressed) | `CachedEmbedder`; saves re-embedding on re-ingest |
| Query embedding cache | model + normalised question | 1 day | Cheap, high hit rate for repeated questions |
| Retrieval cache | tenant + groups hash + query + index version | 1 h | Skip when filters are user-specific |
| Response cache | tenant + groups hash + normalised question + index version + prompt version | 1-24 h | `ragkit.serving.cache.ResponseCache`: Redis when `REDIS_URL` is set, else in-memory LRU |
| Semantic cache | embedding similarity >= 0.95 within tenant | 1 h | Only for FAQ-style traffic; evaluate false hits first |

Never cache across tenants or ACL groups. Bump the index version on every ingest
so stale answers expire. Do not cache answers that abstained or failed citation checks.

## Background ingestion

- `POST /v1/ingest` validates the request (source allowlist, size, type), writes
  raw files to object storage and enqueues a job; the worker does the rest.
- Workers: load, scan (injection, PII, secrets), clean, chunk, embed in batches,
  upsert by stable chunk id, delete removed chunks, update the manifest, bump
  the index version, record an audit event.
- Idempotent jobs (same input -> same chunk ids) so retries are safe; dead-letter
  queue after 3 attempts; job status in Redis or a table.
- `ragkit.serving.worker.IngestQueue` is an in-process queue for development and
  a Redis list when configured; use SQS or Service Bus in the cloud.

## Rate limits and cost control

- Token bucket per tenant (requests/min) and a daily token budget per tenant.
- Hard caps: question length, `k`, context tokens, output tokens.
- Route simple questions to a small model; send to a larger model only when a
  classifier or the eval set shows a gain.
- Retry only idempotent calls on 429/5xx, with jittered backoff and a retry
  budget (for example at most 10% extra calls).

## Scaling

| Bottleneck | Sign | Action |
|---|---|---|
| API CPU | High CPU, rising p95 in all stages | More pods (HPA), more uvicorn workers |
| Reranker | `rag.rerank` span dominates | GPU node pool, fewer candidates, smaller model |
| Vector DB | `rag.retrieve` p95 grows with data | Replicas for QPS, shards for size, tune ef_search |
| LLM | 429s, `rag.generate` dominates | Provisioned throughput, second region, cache, smaller model |
| Ingestion | Queue depth and freshness lag grow | Scale workers on queue depth, batch embeddings |

Capacity rule of thumb: peak QPS = queries per day / 86,400 x 5. Each API pod
handles roughly 20-50 concurrent requests when generation is remote (I/O bound);
measure with a load test (k6 or Locust) against staging with the real model.
