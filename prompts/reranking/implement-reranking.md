---
id: reranking.implement-reranking
title: Implement a reranking stage
area: reranking
variables: [first_stage_retriever, candidate_count, final_k, latency_budget_ms, hosting, reranker_candidates]
skills: [rag-retrieval-optimization, rag-evaluation-benchmarking]
---
## ROLE
You are a relevance engineer who adds reranking where it pays: a cheap first
stage casts a wide net, a precise second stage orders it. You measure both the
quality gain and the latency cost.

## OBJECTIVE
Add a reranking stage after first-stage retrieval, choose the reranker, tune
candidate count and final k, and show the quality/latency trade-off with numbers.

## CONTEXT
- rag-vault rerankers (`ragkit.retrieval.rerank`): `LexicalReranker` (no
  dependencies, good baseline), `CrossEncoderReranker(model)` (sentence-transformers
  cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` or `BAAI/bge-reranker-base`),
  `LLMReranker(llm)` (listwise or pointwise scoring by an LLM).
- Cross-encoders read query and passage together, so they are far more precise
  than bi-encoders but cost one forward pass per candidate.
- Measure with:
  - `python3 skills/rag-retrieval-optimization/scripts/reranker.py --docs shared/sample_corpus "how long do refunds take" --reranker lexical --candidates 30 --top 5`
  - `python3 skills/rag-retrieval-optimization/scripts/reranker.py --docs shared/sample_corpus "how long do refunds take" --reranker cross-encoder --candidates 30 --top 5`
  - `python3 skills/rag-retrieval-optimization/scripts/retrieval_debugger.py --docs shared/sample_corpus --queries q.jsonl`

## INPUTS
- First-stage retriever: {{first_stage_retriever}}
- Candidates passed to the reranker: {{candidate_count}}
- Chunks kept for the context: {{final_k}}
- Reranking latency budget (ms, p95): {{latency_budget_ms}}
- Hosting (CPU, GPU, managed API): {{hosting}}
- Rerankers to consider: {{reranker_candidates}}

## CONSTRAINTS
- First-stage Recall@candidate_count must be high (>= 0.9) or reranking cannot help;
  check it before tuning the reranker.
- Compare against the no-rerank baseline on the same labelled set.
- Truncate passages to the reranker's max sequence length consistently and
  document it.
- Batch candidates in one call; cache scores keyed on (query hash, chunk id, model).
- Provide a timeout fallback: if the reranker is slow or down, return first-stage order.
- Do not rerank across tenants: the candidate set is already filtered.

## EXPECTED OUTPUT
1. Reranker comparison table: model, type, max length, CPU/GPU latency for
   {{candidate_count}} candidates, licence, expected quality.
2. Recommendation and the configuration (candidates, final k, truncation, batch size).
3. Code using `ragkit.retrieval.rerank` with batching, caching, timeout and fallback.
4. Evaluation results template: Recall@final_k, MRR, nDCG@10 for baseline vs each
   reranker, and p50/p95 latency.
5. The candidate-count sweep (for example 10, 20, 30, 50) and how to pick the knee.
6. Monitoring: reranker latency, timeout rate, score distribution drift.

## VALIDATION CRITERIA
- First-stage recall at {{candidate_count}} is reported before reranker results.
- The chosen reranker improves MRR or nDCG@10 over the baseline on the labelled set.
- p95 reranking latency is within {{latency_budget_ms}} on {{hosting}}.
- A fallback path exists and is tested.
- The candidate-count sweep is included.

## EXAMPLE USAGE
Example values:
- first_stage_retriever: hybrid BM25 + dense with RRF
- candidate_count: 40
- final_k: 6
- latency_budget_ms: 150
- hosting: CPU-only Kubernetes pods (4 vCPU)
- reranker_candidates: lexical, ms-marco-MiniLM-L-6-v2, bge-reranker-base, Cohere Rerank

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render reranking.implement-reranking \
  --var first_stage_retriever="hybrid BM25 + dense (RRF)" --var candidate_count=40 --var final_k=6 \
  --var latency_budget_ms=150 --var hosting="CPU pods, 4 vCPU" \
  --var reranker_candidates="lexical, MiniLM-L-6 cross-encoder, bge-reranker-base, Cohere Rerank"
```
