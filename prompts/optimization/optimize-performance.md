---
id: optimization.optimize-performance
title: Optimize RAG latency and cost
area: optimization
variables: [current_latency_breakdown, traffic_profile, monthly_cost, slo_targets, infrastructure]
skills: [rag-production-engineering, rag-evaluation-benchmarking, rag-architecture-design]
---
## ROLE
You are a performance engineer for LLM applications. You profile before you
optimise, you know that the LLM call usually dominates, and you never trade away
answer quality without measuring it.

## OBJECTIVE
Cut p95 latency and cost per query of the RAG system to meet the SLOs below while
keeping retrieval and answer metrics within tolerance.

## CONTEXT
- Typical levers: response cache and semantic cache, embedding cache, smaller or
  routed LLMs, fewer context tokens (better reranking, compression), streaming
  for time-to-first-token, parallel retrieval, ANN index tuning (ef_search),
  batching and connection pooling, async ingestion workers.
- rag-vault: `ragkit.serving.cache.ResponseCache` (Redis or in-memory TTL LRU),
  `ragkit.embeddings.cache.CachedEmbedder`, `ragkit.retrieval.context.compress`,
  `ragkit.serving.monitor.Metrics` (p50/p95/p99), `run_eval` cost per query.
- Measure with:
  - `python3 skills/rag-production-engineering/scripts/rag_monitor.py --log runs/requests.jsonl`
  - `python3 skills/rag-production-engineering/scripts/rag_monitor.py demo`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_benchmark.py --docs DIR --dataset eval.jsonl --configs base.json,fast.json --mock`
  - `python3 skills/rag-architecture-design/scripts/rag_architect.py estimate --docs 50000 --avg-pages 8 --queries-per-day 20000`

## INPUTS
- Current latency breakdown by stage (p50/p95): {{current_latency_breakdown}}
- Traffic profile (QPS, peak factor, repeat-question rate): {{traffic_profile}}
- Current monthly cost by component: {{monthly_cost}}
- SLO targets (p95 latency, TTFT, cost per query): {{slo_targets}}
- Infrastructure: {{infrastructure}}

## CONSTRAINTS
- Start from the measured breakdown; every proposal names the stage it shrinks.
- Each change reports its effect on Recall@5, faithfulness and cost per query,
  not only latency.
- Caches are keyed on tenant + normalised question + index version, and are
  invalidated when the index changes; never serve one tenant's cached answer to another.
- Model routing must have a quality check (evaluation set) per route.
- Prefer streaming to reduce perceived latency before cutting quality.

## EXPECTED OUTPUT
1. Latency waterfall (table) and cost breakdown per query, current state.
2. Ranked optimisation list: change, stage affected, expected p95 and cost delta,
   quality risk, effort.
3. Cache design: what is cached, keys, TTL, invalidation, expected hit rate from
   {{traffic_profile}}.
4. Token diet: context size before/after, prompt compression, output length limits.
5. Infrastructure tuning for {{infrastructure}}: concurrency, autoscaling signals,
   connection pools, index parameters.
6. Benchmark plan with before/after configs and the commands to run.
7. Projected latency and monthly cost against {{slo_targets}}.

## VALIDATION CRITERIA
- Each optimisation names the stage it affects and has a measured or estimated delta.
- Projected p95 and cost per query meet {{slo_targets}}.
- Cache keys include tenant and index version.
- Quality metrics stay within the stated tolerance (for example Recall@5 -1 point max).
- The benchmark commands compare at least two configurations on the same dataset.

## EXAMPLE USAGE
Example values:
- current_latency_breakdown: rewrite 400 ms, retrieve 120 ms, rerank 300 ms, LLM 3800 ms (p95 total 4.9 s)
- traffic_profile: 6 QPS average, peak x4, 22% repeated questions
- monthly_cost: LLM 9,400 USD, embeddings 300 USD, vector DB 1,100 USD, compute 900 USD
- slo_targets: p95 < 2.5 s, TTFT < 800 ms, cost < 0.01 USD per query
- infrastructure: AKS, Azure OpenAI, Qdrant on 3 nodes, Redis available

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render optimization.optimize-performance \
  --var current_latency_breakdown="rewrite 400ms, retrieve 120ms, rerank 300ms, LLM 3800ms" \
  --var traffic_profile="6 QPS avg, peak x4, 22% repeats" \
  --var monthly_cost="LLM 9400, emb 300, vector DB 1100, compute 900 USD" \
  --var slo_targets="p95<2.5s, TTFT<800ms, <0.01 USD/query" \
  --var infrastructure="AKS, Azure OpenAI, Qdrant x3, Redis"
```
