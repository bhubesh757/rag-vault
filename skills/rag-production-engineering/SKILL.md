---
name: rag-production-engineering
description: Takes a RAG pipeline to production - FastAPI service with REST and streaming (SSE) endpoints, API-key or token auth, multi-tenancy with tenant forced into every filter, Redis response cache, background ingestion workers and queues, structured logging, tracing, Prometheus metrics, monitoring and alerting, Docker, Kubernetes, CI/CD with an evaluation gate, and AWS or Azure deployment. Use when someone asks to serve, deploy, scale, containerise, monitor or operate a RAG system, build a RAG API, add streaming, caching, auth or tenants, set SLOs and alerts, or plan a production rollout. Includes rag_pipeline.py, rag_api.py and rag_monitor.py.
---

# RAG production engineering

A notebook that answers questions is about 20% of a RAG product. The rest is the
service around it: identity, tenancy, caching, background ingestion, streaming,
observability, deployment and a release process that cannot ship a regression.

## When to use

- Wrapping a working pipeline in an API (REST and streaming)
- Adding auth, tenants, rate limits, a cache or background ingestion
- Containerising and deploying to Kubernetes, AWS or Azure
- Defining SLOs, dashboards and alerts; investigating latency or cost
- Setting up CI/CD with tests and an evaluation gate

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in
> steps 6, 9 and 12 for the serving layer and operations.

## Reference architecture

```mermaid
flowchart LR
    C[Client or UI] --> GW["Gateway: TLS, WAF, rate limit"]
    GW --> API["RAG API pods (FastAPI)"]
    API --> AUTH["Auth: key or token to tenant and groups"]
    AUTH --> CACHE{"Response cache (Redis)"}
    CACHE -->|hit| API
    CACHE -->|miss| RET["Retrieve: hybrid, filter, rerank"]
    RET --> VDB[(Vector DB)]
    RET --> GEN["LLM: generate or stream"]
    GEN --> API
    API -->|"POST /v1/ingest"| Q[(Job queue)]
    Q --> W[Ingestion workers]
    W --> VDB
    W --> OBJ[(Object storage: raw docs)]
    API -.-> OBS["Logs, traces, metrics"]
    W -.-> OBS
    OBS --> AL[Alerts and dashboards]
```

The API is stateless; state lives in the vector DB, cache, queue and object
storage. Scale API pods on CPU or in-flight requests, workers on queue depth.

## API contract (ragkit.serving.api)

| Method | Path | Purpose | Notes |
|---|---|---|---|
| GET | `/health` | Liveness and readiness | No auth; checks store and LLM reachability on `?deep=1` if added |
| GET | `/metrics` | Prometheus text | Scrape from inside the cluster only |
| POST | `/v1/query` | Answer with citations | Body: question, optional filter, k; returns answer, citations, usage, latency |
| POST | `/v1/query/stream` | Server-sent events | Events: sources first, then tokens, then done with usage |
| POST | `/v1/ingest` | Queue documents for ingestion | Returns a job id; work happens in the worker |
| GET | `/v1/jobs/{id}` | Ingestion job status | queued, running, done, failed with counts |

Auth header `X-API-Key`. Keys map to a tenant and groups through `RAG_API_KEYS`
(a JSON object in an environment variable or secret store). The server forces
the caller's tenant and groups into every retrieval filter; a tenant in the
request body is ignored. Error format, versioning and pagination:
[references/serving-and-scaling.md](references/serving-and-scaling.md).

## Production defaults

| Concern | Default | Why |
|---|---|---|
| Auth | API key per client mapped to tenant + groups; OIDC/JWT for user-facing apps | Identity decides the filter, not the request |
| Tenancy | Namespace per tenant, tenant filter as a second guard | Isolation survives a missing filter bug |
| Cache | Redis, key = tenant + groups hash + normalised question + index version, TTL 1-24 h | Never share answers across tenants or ACL groups |
| Ingestion | Queue + workers, idempotent upserts by chunk id, manifest for incremental updates | API latency independent of ingest load |
| Streaming | SSE with sources first; check citations at the end | Time to first token under 1 s |
| Timeouts | Retrieval 2 s, LLM 30 s, total 45 s; retries with backoff on 429/5xx only | No hung workers |
| Fallbacks | Second LLM region or model; degrade to "sources only" on LLM failure | Partial answer beats an error |
| Limits | Per-tenant rate limit and token budget; max question length; max k | Cost and abuse control |
| Secrets | Environment variables injected from Key Vault / Secrets Manager | Never in images or config files |
| Logging | JSON logs with request id, tenant, latency, token counts; no raw PII | Debuggable and compliant |

## Observability

| Signal | What | Alert when |
|---|---|---|
| Latency | p50/p95/p99 total and per stage (retrieve, rerank, generate) | p95 above SLO for 10 min |
| Errors | 5xx rate, LLM errors, timeouts | > 1% for 5 min |
| Quality | "I don't know" rate, empty retrievals, citation-check failures, feedback | 2x baseline |
| Cost | Tokens in/out per tenant, cost per query | Daily budget at 80% |
| Ingestion | Queue depth, job failures, index freshness lag | Lag above freshness SLO |
| Cache | Hit rate | Sudden drop (index version bump is expected) |

Trace every request with one span per stage (rewrite, retrieve, rerank, build
context, generate) and the chunk ids as span attributes, not chunk text. Log
schema, trace spans, alert rules file and runbook:
[references/observability.md](references/observability.md).

## Deployment path

1. **Container**: multi-stage Dockerfile, non-root user, read-only filesystem,
   health checks; optional backends installed only in the image that needs them.
2. **Kubernetes**: Deployment for API and workers, HPA, PodDisruptionBudget,
   resource limits, readiness probe on `/health`, secrets from the cloud secret
   store, NetworkPolicy so only the API reaches the vector DB.
3. **CI/CD**: lint, unit tests in mock mode, `rag_api.py smoke`, evaluation gate
   (`rag-evaluation-benchmarking`), security scan of new documents
   (`rag-security-engineering`), image build and scan, deploy to staging, smoke,
   canary 10% with metric checks, then 100%.
4. **Cloud**: managed services where they exist (table below).

| Component | AWS | Azure |
|---|---|---|
| Containers | EKS or ECS Fargate | AKS or Container Apps |
| LLM and embeddings | Bedrock, or OpenAI via egress | Azure OpenAI |
| Vector DB | OpenSearch, Aurora PostgreSQL + pgvector, or self-hosted Qdrant | Azure AI Search, PostgreSQL Flexible + pgvector, or Qdrant |
| Cache | ElastiCache for Redis | Azure Cache for Redis |
| Queue | SQS | Service Bus or Storage Queues |
| Object storage | S3 | Blob Storage |
| Secrets | Secrets Manager | Key Vault |
| Observability | CloudWatch, X-Ray, Managed Prometheus/Grafana | Azure Monitor, Application Insights, Managed Grafana |
| Identity | Cognito or corporate IdP via OIDC | Entra ID |

Dockerfile, Kubernetes manifests, CI pipeline and both cloud layouts:
[references/deployment.md](references/deployment.md).

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Tenant A sees tenant B's answer | Cache key without tenant or groups | Key on tenant + groups hash + index version |
| p95 doubles at peak | LLM rate limits, sequential retrieval | Token-bucket per tenant, parallel retrievers, provider fallback |
| Stale answers after a document update | Cache not tied to index version | Bump index version on ingest; include it in the key |
| API slow during bulk ingest | Ingest inside request handlers | Queue + separate worker deployment |
| Streams cut off after 60 s | Proxy or load balancer idle timeout | Raise idle timeout, send SSE keep-alive comments |
| Costs spike overnight | Retry storms, unbounded k or context | Retry budget, caps on k and context tokens, budget alerts |
| Secrets in logs | Logging full requests or env | Structured logs with an allowlist of fields |

## Tools

Run from this skill's folder. `--mock` needs no key and no network.

```bash
# End-to-end pipeline from the command line (ingest + retrieve + answer)
python3 scripts/rag_pipeline.py --docs ../../shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
python3 scripts/rag_pipeline.py --docs ../../shared/sample_corpus "What restocking fee applies?" --mock --stream
python3 scripts/rag_pipeline.py --docs ../../shared/sample_corpus "What restocking fee applies?" --config data/config.json --mock

# API: in-process smoke test of every endpoint (needs fastapi), then serve
python3 scripts/rag_api.py smoke
python3 scripts/rag_api.py serve --host 127.0.0.1 --port 8000 --docs ../../shared/sample_corpus --mock

# Monitoring: summarise a request log and evaluate alert rules, or run a demo
python3 scripts/rag_monitor.py demo
python3 scripts/rag_monitor.py --log data/requests.jsonl --alerts data/alerts.json
```

Expected output: `rag_pipeline.py` prints the answer with `[chunk_id]` citations,
sources, tokens and latency (`--stream` prints tokens as they arrive);
`rag_api.py smoke` prints PASS per endpoint (health, metrics, auth rejected,
query with citations, tenant isolation, stream, ingest job); `rag_monitor.py`
prints request count, error rate, latency p50/p95/p99, tokens and cost, and any
alert that fired (exit 1 when an alert fires). A missing `fastapi`/`uvicorn`
exits 3 with the `pip install` line.

Calling the served API:

```bash
export RAG_API_KEYS='{"dev-key-acme": {"tenant": "acme", "groups": ["all"]}}'   # local only
curl -s -H "X-API-Key: dev-key-acme" -H "Content-Type: application/json" \
  -d '{"question": "What is the refund window?"}' http://127.0.0.1:8000/v1/query
curl -N -H "X-API-Key: dev-key-acme" -H "Content-Type: application/json" \
  -d '{"question": "What is the refund window?"}' http://127.0.0.1:8000/v1/query/stream
```

Library use:

```python
from ragkit.pipeline import RAGPipeline
from ragkit.serving.api import create_app

pipeline = RAGPipeline.mock(); pipeline.ingest(["docs/"], tenant="acme")
app = create_app(pipeline)          # api keys from RAG_API_KEYS; run with uvicorn
```

Prompts: `deployment.deploy-to-production`, `optimization.optimize-performance`.

## Connections

- Pattern, capacity and cost before building: `rag-architecture-design`.
- Incremental ingestion and the manifest behind the workers: `rag-document-ingestion`.
- Store sizing, replicas and backups: `rag-vector-database`.
- The evaluation gate in CI and online quality metrics: `rag-evaluation-benchmarking`.
- Threat model, ACLs, tenant isolation tests, audit log: `rag-security-engineering`.
- Long-running agent workflows behind the API: `rag-agentic-workflows`.

## Example prompts

- "Wrap our RAG pipeline in a FastAPI service with streaming and API-key auth."
- "Deploy this RAG API to AKS with Azure OpenAI and Key Vault."
- "Add a Redis cache without leaking answers between tenants."
- "Move ingestion out of the request path into background workers."
- "What should we monitor and alert on for a RAG service? Set SLOs."
- "Write the CI/CD pipeline with tests, an evaluation gate and a canary rollout on AWS."

## Further reading

- [references/deployment.md](references/deployment.md) - Dockerfile, Kubernetes manifests, CI/CD, AWS and Azure layouts
- [references/observability.md](references/observability.md) - log schema, tracing, metrics, alert rules, SLOs, runbook
- [references/serving-and-scaling.md](references/serving-and-scaling.md) - API design, caching, queues, multi-tenancy, rate limits, scaling
