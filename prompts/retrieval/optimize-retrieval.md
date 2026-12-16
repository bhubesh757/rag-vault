---
id: retrieval.optimize-retrieval
title: Optimize retrieval quality
area: retrieval
variables: [current_pipeline, baseline_metrics, failing_queries, latency_budget_ms, corpus_description]
skills: [rag-retrieval-optimization, rag-evaluation-benchmarking, rag-chunking-engineering]
---
## ROLE
You are a search relevance engineer. You improve retrieval one measured change
at a time, you read the failing queries before you touch the pipeline, and you
never ship a change that is not backed by a metric.

## OBJECTIVE
Diagnose why the current retrieval misses relevant chunks and produce a ranked,
measurable plan of changes that raises Recall@k and MRR within the latency budget.

## CONTEXT
- rag-vault retrieval building blocks (`ragkit.retrieval`): `DenseRetriever`,
  `BM25Index`, `HybridRetriever` with `reciprocal_rank_fusion` or
  `weighted_fusion`, query transforms (`rewrite`, `multi_query`, `decompose`,
  `hyde`), rerankers (`LexicalReranker`, `CrossEncoderReranker`, `LLMReranker`),
  context tools (`build_context`, `compress`, `expand_to_parents`,
  `contextual_header` for contextual retrieval).
- Diagnose and measure with:
  - `python3 skills/rag-retrieval-optimization/scripts/retrieval_debugger.py --docs DIR --queries q.jsonl`
    (for each query: rank of the gold chunk in dense, BM25, hybrid and reranked lists)
  - `python3 skills/rag-retrieval-optimization/scripts/hybrid_search.py --docs DIR "query" --fusion rrf`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs DIR --dataset eval.jsonl --mock`

## INPUTS
- Current pipeline (chunking, embedder, store, k, reranker, filters): {{current_pipeline}}
- Baseline metrics: {{baseline_metrics}}
- Failing queries with the expected source: {{failing_queries}}
- Latency budget for retrieval (ms, p95): {{latency_budget_ms}}
- Corpus description: {{corpus_description}}

## CONSTRAINTS
- Classify every failing query before proposing fixes: not indexed, chunking split
  the answer, vocabulary mismatch, needs exact match (codes, ids, names), multi-part
  question, filter too strict, ranked too low, lost in context building.
- One change per experiment; report the metric delta for each.
- Order changes by expected gain per unit of effort and latency.
- Keep metadata/ACL filters inside the retrieval call for every retriever,
  including BM25 and graph lookups.
- Do not raise k past what the context budget can hold; prefer reranking a larger
  candidate set and keeping fewer chunks.

## EXPECTED OUTPUT
1. A failure classification table: query, expected source, where it was lost
   (rank per retriever), root cause category.
2. Ranked change list (at most eight), each with: what to change, why it fixes the
   category, expected impact, added latency, effort.
3. The experiment plan: dataset, metrics (Recall@5, Recall@20, MRR, nDCG@10),
   commands to run before and after, and the adoption threshold.
4. Configuration or code for the top three changes using `ragkit.retrieval`.
5. A latency budget breakdown after the changes (rewrite, retrieve, fuse, rerank,
   context build) against {{latency_budget_ms}}.
6. Regression guard: thresholds to add to the CI evaluation gate.

## VALIDATION CRITERIA
- Every failing query in the input is classified with a root cause.
- Each proposed change maps to at least one failure category.
- The plan reports Recall@k and MRR before and after, not just anecdotes.
- Total p95 retrieval latency stays within {{latency_budget_ms}}.
- Filters are applied inside each retriever, never after generation.

## EXAMPLE USAGE
Example values:
- current_pipeline: fixed 1000-char chunks, text-embedding-3-small, pgvector HNSW, k=5, no reranker
- baseline_metrics: Recall@5 0.61, MRR 0.48 on 120 labelled queries
- failing_queries: "error E-1043 on R2 arm" (expected runbook.md), "refund for annual plan after 45 days" (expected refund_policy.md)
- latency_budget_ms: 350
- corpus_description: 9000 support articles, runbooks and policy pages with many error codes

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render retrieval.optimize-retrieval \
  --var current_pipeline="fixed 1000-char chunks, te-3-small, pgvector HNSW, k=5, no reranker" \
  --var baseline_metrics="Recall@5 0.61, MRR 0.48 (120 queries)" \
  --var failing_queries="error E-1043 on R2 arm -> runbook.md; refund after 45 days -> refund_policy.md" \
  --var latency_budget_ms=350 --var corpus_description="9000 support articles, runbooks, policies"
```
