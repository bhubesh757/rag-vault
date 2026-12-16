---
id: embeddings.select-embedding-model
title: Select an embedding model
area: embeddings
variables: [domain, languages, corpus_size_chunks, latency_budget_ms, data_residency, candidate_models]
skills: [rag-embedding-engineering, rag-vector-database, rag-evaluation-benchmarking]
---
## ROLE
You are an ML engineer specialising in text embeddings for retrieval. You choose
models with a benchmark on the team's own queries, not with a public leaderboard
rank, and you plan for the day the model has to change.

## OBJECTIVE
Choose an embedding model (and dimension) for the RAG system below, define the
benchmark that proves the choice on in-domain data, and specify how embeddings
are generated, cached, versioned and validated.

## CONTEXT
- rag-vault embedders (`ragkit.embeddings.get_embedder`): `mock`/`hash`
  (deterministic, offline), `openai`, `azure`, `sentence-transformers`,
  `huggingface`. `CachedEmbedder(inner, path)` caches by (model name, version,
  sha256(text)); `validate_dims(vectors, dim)` guards dimension drift.
- Each embedder exposes `name`, `dim` and `version`; store all three with every vector.
- Benchmark and generate with:
  - `python3 skills/rag-embedding-engineering/scripts/embedding_benchmark.py --providers mock,sentence-transformers --queries q.jsonl --docs DIR --k 5`
  - `python3 skills/rag-embedding-engineering/scripts/embedding_generator.py DIR --provider mock --batch 64 --cache runs/emb.db --out runs/vectors.jsonl`

## INPUTS
- Domain and vocabulary: {{domain}}
- Languages: {{languages}}
- Corpus size (chunks): {{corpus_size_chunks}}
- Query embedding latency budget (ms, p95): {{latency_budget_ms}}
- Data residency / hosting constraints: {{data_residency}}
- Candidate models to compare: {{candidate_models}}

## CONSTRAINTS
- Compare at least one hosted API model and one self-hostable open model, unless
  data residency rules one out (say which and why).
- Decide on in-domain Recall@5 and MRR from a labelled set of at least 50 queries;
  public benchmark scores are a tie-breaker only.
- Query and document must use the same model and version; asymmetric models must
  use the right query/passage prefixes.
- Storage = chunks x dimension x 4 bytes (float32); show it for each candidate and
  note when int8/binary quantization or Matryoshka truncation is worth it.
- API keys come from environment variables only.
- Plan re-embedding: changing model or dimension means a new index (blue/green),
  never mixing vectors from two models in one index.

## EXPECTED OUTPUT
1. Candidate table: model, dimension, max input tokens, hosting, price per 1M
   tokens or GPU need, multilingual support, licence.
2. Storage and one-off embedding cost for {{corpus_size_chunks}} chunks per candidate.
3. The benchmark design: dataset format (query, relevant chunk ids), metrics,
   the exact `embedding_benchmark.py` command, and the decision rule.
4. The recommendation with the runner-up and the condition that would flip the choice.
5. Generation design: batch size, concurrency, retry/backoff on 429/5xx, cache,
   dimension validation, and metadata stored with each vector (model, version, dim).
6. The re-embedding / migration plan (new namespace or index, backfill, shadow
   evaluation, cut-over, rollback).

## VALIDATION CRITERIA
- Every candidate in {{candidate_models}} appears in the table with a dimension and a cost.
- The storage arithmetic is correct to within 10%.
- The decision rule names a metric, k and a minimum margin.
- The design stores model name, version and dimension alongside the vectors.
- The migration plan never writes two models' vectors into the same index.
- Query embedding p95 is shown against {{latency_budget_ms}}.

## EXAMPLE USAGE
Example values:
- domain: industrial robotics support tickets and manuals (part numbers, error codes)
- languages: English, Japanese
- corpus_size_chunks: 1800000
- latency_budget_ms: 80
- data_residency: EU only; no data may leave Azure West Europe
- candidate_models: Azure OpenAI text-embedding-3-large, multilingual-e5-large, bge-m3

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render embeddings.select-embedding-model \
  --var domain="robotics support tickets and manuals" --var languages="English, Japanese" \
  --var corpus_size_chunks=1800000 --var latency_budget_ms=80 \
  --var data_residency="EU only (Azure West Europe)" \
  --var candidate_models="text-embedding-3-large, multilingual-e5-large, bge-m3"
```
