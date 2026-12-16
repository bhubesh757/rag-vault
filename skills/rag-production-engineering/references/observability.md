# Observability for RAG services

## Structured request log

One JSON line per request (this is also the input format idea behind
`rag_monitor.py --log`; check the skill's `data/` sample for the exact fields it reads):

```json
{"ts": "2026-12-16T10:15:02Z", "request_id": "r-8f2c", "tenant": "acme", "route": "/v1/query",
 "status": 200, "latency_ms": 1840, "stage_ms": {"retrieve": 95, "rerank": 160, "generate": 1520},
 "input_tokens": 2310, "output_tokens": 180, "cost_usd": 0.0041, "cache": "miss",
 "k": 5, "chunk_ids": ["refund_policy.md#2", "refund_policy.md#3"], "citations_valid": true,
 "abstained": false, "model": "gpt-4o-mini", "index_version": "2026-12-15"}
```

Rules:

- Log chunk ids, never chunk text or the full prompt in production logs.
- Log the question only if policy allows; otherwise a hash plus PII-redacted text
  (`ragkit.security.pii.redact`).
- Never log headers, API keys or environment variables. Use a field allowlist.
- Request id on every line and returned to the client (`X-Request-ID`).

## Tracing

One trace per request, one span per stage. OpenTelemetry works with every
backend (X-Ray, Application Insights, Tempo, Jaeger, Langfuse, Phoenix).

| Span | Attributes |
|---|---|
| `rag.request` | tenant, route, request_id, cache hit |
| `rag.rewrite` | mode, rewritten query length |
| `rag.retrieve.dense` / `rag.retrieve.bm25` | k, filter keys (not values if sensitive), result count |
| `rag.fuse` | method, candidates |
| `rag.rerank` | model, candidates in/out |
| `rag.context` | tokens, chunk ids |
| `rag.generate` | model, input/output tokens, finish reason, time to first token |
| `rag.verify` | citations valid, unsupported sentences count |

## Metrics (Prometheus names)

| Metric | Type | Labels |
|---|---|---|
| `rag_requests_total` | counter | route, status, tenant |
| `rag_request_latency_seconds` | histogram | route, stage |
| `rag_tokens_total` | counter | direction (in/out), model, tenant |
| `rag_cost_usd_total` | counter | model, tenant |
| `rag_cache_hits_total` / `rag_cache_misses_total` | counter | tenant |
| `rag_retrieval_empty_total` | counter | tenant |
| `rag_abstentions_total` | counter | tenant |
| `rag_citation_failures_total` | counter | tenant |
| `rag_ingest_jobs_total` | counter | status |
| `rag_ingest_queue_depth` | gauge | - |
| `rag_index_freshness_seconds` | gauge | source |

Keep tenant labels only if the number of tenants is small (< 1,000); otherwise
aggregate and put per-tenant usage in logs or a billing table.

## SLOs

| SLO | Target | Window |
|---|---|---|
| Availability (non-5xx) | 99.9% | 30 days |
| Latency p95 `/v1/query` | < 3 s | 30 days |
| Time to first token p95 `/v1/query/stream` | < 1 s | 30 days |
| Index freshness | 95% of changes searchable within 15 min | 7 days |
| Answer quality (sampled judge faithfulness) | >= 0.9 | 7 days |

## Alert rules

`rag_monitor.py --alerts` evaluates a rules file against the request log. The
idea, in JSON (check the skill's `data/` sample for the exact schema):

```json
[
  {"name": "p95 latency", "metric": "latency_p95_ms", "op": ">", "value": 3000},
  {"name": "error rate", "metric": "error_rate", "op": ">", "value": 0.01},
  {"name": "abstention spike", "metric": "abstain_rate", "op": ">", "value": 0.2},
  {"name": "cost per query", "metric": "cost_per_query_usd", "op": ">", "value": 0.01}
]
```

In production, the same rules live in Prometheus Alertmanager, CloudWatch
alarms or Azure Monitor alerts. Page only on user-visible symptoms (availability,
latency, isolation); everything else is a ticket.

## Dashboards

1. **Traffic and health**: requests/s, error rate, p50/p95/p99 by stage.
2. **Quality**: abstention rate, empty retrievals, citation failures, feedback,
   sampled faithfulness.
3. **Cost**: tokens and cost per query by model and tenant, cache hit rate.
4. **Ingestion**: queue depth, job outcomes, freshness lag per source.

## Runbook

| Alert | First checks | Mitigation |
|---|---|---|
| p95 latency high | Which stage span grew? LLM provider status? Cache hit rate? | Switch to fallback model/region, lower candidates, scale pods |
| Error rate high | 429 vs 5xx from the LLM; vector DB health | Back off, failover, serve "sources only" |
| Abstention spike | Recent ingest or index version change? Empty retrievals? | Roll back index version; check filters and ACL sync |
| Citation failures | Prompt or model change deployed? | Roll back prompt version |
| Freshness lag | Queue depth, worker errors, source connector auth | Scale workers, fix connector credentials |
| Cross-tenant result reported | Treat as a security incident | Disable cache, run isolation test, audit log review (`rag-security-engineering`) |
