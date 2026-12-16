# RAG metrics: formulas and interpretation

Notation: for one question, `R` is the ranked list of retrieved chunk ids, `G` the
set of gold (relevant) ids, `R@K` the first K of `R`. Dataset scores are the mean
over questions unless stated. ragkit module in brackets.

## Retrieval metrics [`ragkit.evaluation.retrieval_metrics`]

| Metric | Formula | Notes |
|---|---|---|
| Recall@K | \|R@K ∩ G\| / \|G\| | `recall_at_k`. With one gold chunk it equals hit rate. The main retrieval number. |
| Precision@K | \|R@K ∩ G\| / K | `precision_at_k`. Falls as K grows; low precision means noisy context and more tokens. |
| Hit rate@K | 1 if R@K ∩ G ≠ ∅ else 0 | `hit_rate_at_k`. "Did we find anything useful at all?" |
| MRR | 1 / rank of the first gold id in R (0 if none) | `mrr`. Sensitive to the top of the list, which is what the LLM reads first. |
| nDCG@K | DCG@K / IDCG@K, DCG = Σ rel_i / log2(i + 1) | `ndcg_at_k`. Binary relevance by default; graded relevance (2 = answer, 1 = related) if the dataset has it. |

Gold matching: ragkit matches a retrieved chunk as gold when its id is in
`gold_chunk_ids`, or its document source ends with one of `gold_chunk_sources`.
Source-level labels survive re-chunking; id-level labels are stricter but must be
regenerated when chunk boundaries change.

Choose K to match what the LLM actually sees (final k after reranking, usually 5).
Also measure **candidate recall** at the first-stage K (20-50): if candidate
recall is low, no reranker can help.

Edge cases: an empty gold set is skipped for retrieval metrics (unanswerable
questions); an empty result list scores 0.

## Answer metrics [`ragkit.evaluation.answer_metrics`]

| Metric | Heuristic (offline, default) | LLM judge (optional `judge=LLM`) |
|---|---|---|
| Faithfulness | Share of answer sentences whose content tokens are mostly found in the context | Split the answer into claims; judge each claim supported / not supported by the context |
| Answer relevancy | Token overlap between question and answer, penalising "I don't know" when an answer exists | Judge generates likely questions from the answer; similarity to the real question |
| Context precision | Rank-weighted share of retrieved chunks that contain ground-truth content | Judge labels each chunk relevant or not; precision weighted by rank |
| Context recall | Share of ground-truth sentences covered by the context | Judge attributes each ground-truth sentence to the context |
| Citation correctness | Cited ids that exist and were in the context (validity); cited ids that are gold (accuracy) | Same; plus judge checks the cited chunk supports the sentence |
| Hallucinations | `detect_hallucinations(answer, contexts)` returns sentences with low support, numbers or names absent from the context | Judge returns unsupported claims |

How to read combinations:

| Recall | Faithfulness | Answer correct? | Diagnosis |
|---|---|---|---|
| Low | any | No | Retrieval: chunking, hybrid, rewrite, filters |
| High | Low | No | Generation: prompt rules, context order, model |
| High | High | No | Wrong or stale source content, or a bad ground truth |
| High | High | Yes but uncited | Citation format or post-check |

Heuristic scores are good for regression detection (same metric, before vs
after) and cheap enough to run on every commit. They are not absolute quality
numbers: a paraphrased but correct answer can score lower than a copied one. Use
an LLM judge (or Ragas/DeepEval) for release decisions and calibrate it against
50 human-labelled answers.

## Abstention

For `answerable: false` cases the right answer is a refusal ("I don't know based
on the provided documents"). Report separately:

- **Abstention precision**: of the answers that refused, how many were unanswerable.
- **Abstention recall**: of the unanswerable cases, how many refused.

Low abstention recall means hallucinations on missing information; low precision
means the system gives up too easily (often a retrieval problem).

## System metrics [`ragkit.evaluation.benchmark`]

| Metric | How | Notes |
|---|---|---|
| Latency p50 / p95 / p99 | Wall time per question, percentiles over the run | Report per stage when possible: rewrite, retrieve, rerank, generate |
| Time to first token | For streaming answers | Matters more than total latency in chat UIs |
| Tokens in / out | From `Answer.usage` | Input tokens are usually 80-95% of cost |
| Cost per query | tokens x price per 1k (embedding of the query + generation + judge if any) | Keep the price table in config; mock mode reports token-based cost with the default table |
| Retrieval calls per query | Count | Agentic and multi-query multiply this |

## Statistical care

- With 100 questions, a 3-point change in a mean is often noise. Use a paired
  bootstrap over questions (resample 1,000 times) and report the 95% interval of
  the difference between configs.
- Compare configs on the same dataset, same seed and same model versions.
- Look at the per-question diff: wins and losses, not only the average.
