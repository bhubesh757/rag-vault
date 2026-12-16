# RAG cost estimation

Prices change often. Every number below is an assumption to replace with your
provider's current price list; the formulas are what matter.
`python3 scripts/rag_architect.py estimate` implements them with default prices.

## Formulas

```
pages            = documents x avg_pages
tokens_corpus    = pages x tokens_per_page                  (~500 for dense prose)
chunks           = tokens_corpus / (chunk_tokens - overlap_tokens)
embed_one_off    = tokens_corpus x (1 + overlap ratio) / 1e6 x price_embed_per_1M
vector_storage   = chunks x dim x 4 bytes x index_overhead (1.5-2) x replicas

queries_month    = queries_per_day x 30
peak_qps         = queries_per_day / 86400 x peak_factor
input_tokens_q   = system + question + k x chunk_tokens      (+ history)
output_tokens_q  = average answer length                     (~200-400)
llm_month        = queries_month x (input_tokens_q x price_in + output_tokens_q x price_out) / 1e6
query_embed      = queries_month x 30 tokens / 1e6 x price_embed_per_1M   (negligible)
rerank_month     = queries_month x candidates x price_per_rerank_pair (if API)
reembed_month    = changed_docs_month x avg_pages x tokens_per_page / 1e6 x price_embed_per_1M
cost_per_query   = (llm + rerank + vector DB + compute) / queries_month
cache_saving     = llm_month x cache_hit_rate
```

## Default assumptions (replace them)

| Item | Assumed value | Notes |
|---|---|---|
| Tokens per page | 500 | 300 for slides, 800 for dense legal text |
| Chunk size / overlap | 500 / 50 tokens | |
| Embedding price | 0.02 USD per 1M tokens | Small hosted model class |
| LLM input / output | 0.15 / 0.60 USD per 1M tokens | Small fast model class |
| Large LLM input / output | 2.50 / 10.00 USD per 1M tokens | For routed hard questions |
| k x chunk tokens | 5 x 500 = 2,500 | Plus ~500 tokens of instructions |
| Answer length | 300 tokens | |
| Peak factor | 5 | Business-hours traffic |
| Managed vector DB | ~70 USD per month per 1M 1536-dim vectors | Varies 3-5x by vendor and tier |

## Worked example

50,000 documents x 12 pages, 20,000 queries/day.

| Step | Calculation | Result |
|---|---|---|
| Pages | 50,000 x 12 | 600,000 |
| Corpus tokens | 600,000 x 500 | 300M |
| Chunks | 300M / 450 | ~667k |
| One-off embedding | 300M x 1.1 / 1e6 x 0.02 | ~6.6 USD |
| Vector storage (1536 dims) | 667k x 1536 x 4 x 1.75 x 2 replicas | ~14 GB RAM |
| Queries / month | 20,000 x 30 | 600,000 |
| Peak QPS | 20,000 / 86,400 x 5 | ~1.2 |
| LLM / query | 3,000 in x 0.15 + 300 out x 0.60, per 1M | ~0.00063 USD |
| LLM / month | 600,000 x 0.00063 | ~378 USD |
| With 25% cache hits | 378 x 0.75 | ~284 USD |

Lesson: embedding the corpus is almost free; the LLM, the vector database tier
and engineering time dominate. Reranking that lets you cut k from 10 to 5 halves
the largest line item.

## Cost levers, in order of impact

1. **Fewer context tokens** - rerank and keep 4-6 chunks, compress, dedupe.
2. **Model routing** - a small model by default, a large model only when a
   classifier or low confidence says so; verify both routes on the eval set.
3. **Caching** - response cache (exact) and semantic cache (similar questions),
   keyed on tenant and index version.
4. **Shorter answers** - set `max_tokens`, ask for concise answers.
5. **Right-size the vector DB** - quantization, fewer replicas off-peak, pgvector
   when Postgres already exists.
6. **Batch ingestion** - batch embedding calls, embedding cache, only re-embed changed text.

Track cost per query and per tenant in production (`ragkit.evaluation.benchmark.run_eval`
reports cost per query offline; `rag_monitor.py` summarises request logs).
