---
id: retrieval.implement-hybrid-search
title: Implement hybrid (BM25 + dense) search
area: retrieval
variables: [vector_database, language, query_examples, filter_fields, framework]
skills: [rag-retrieval-optimization, rag-vector-database]
---
## ROLE
You are a search engineer who builds hybrid retrieval: lexical search for exact
terms, dense search for meaning, fused into one ranked list that respects
permissions.

## OBJECTIVE
Implement hybrid search (BM25 + dense vectors with rank fusion) for the stack
below, with metadata filtering in both retrievers, and prove it beats either
retriever alone.

## CONTEXT
- rag-vault reference implementation: `ragkit.retrieval.bm25.BM25Index`,
  `ragkit.retrieval.dense.DenseRetriever`, `ragkit.retrieval.hybrid.HybridRetriever(dense, sparse, mode="rrf")`,
  `reciprocal_rank_fusion(result_lists, k=60)`, `weighted_fusion(lists, weights)`.
- RRF score for a document = sum over lists of 1 / (k + rank). It needs no score
  normalisation, which is why it is the default; weighted fusion needs min-max
  normalised scores and tuned weights.
- Some engines have native hybrid search (Weaviate, Qdrant sparse vectors,
  Elasticsearch/OpenSearch, pgvector + Postgres full-text); use it when it supports
  your filters.
- Try it:
  - `python3 skills/rag-retrieval-optimization/scripts/retriever.py --docs shared/sample_corpus "refund window" --mode bm25`
  - `python3 skills/rag-retrieval-optimization/scripts/hybrid_search.py --docs shared/sample_corpus "refund window" --fusion rrf`
  - `python3 skills/rag-retrieval-optimization/scripts/hybrid_search.py --docs shared/sample_corpus "refund window" --fusion weighted --filter tenant=acme`

## INPUTS
- Vector database / search engine: {{vector_database}}
- Corpus language(s) (affects tokenizer, stemming, stopwords): {{language}}
- Example queries (include ones with codes, ids or names): {{query_examples}}
- Filter fields (tenant, ACL, type, date): {{filter_fields}}
- Application framework: {{framework}}

## CONSTRAINTS
- Both retrievers receive the same filter; a chunk the user may not see must never
  enter the fused list.
- Retrieve 20-50 candidates per retriever, fuse, then cut to the reranker's input size.
- Keep the BM25 index in sync with the vector store on every upsert and delete
  (same chunk ids).
- Deduplicate by chunk id after fusion; keep the best rank and record which
  retrievers found it (for debugging).
- Tokenizer must match the language: no English stemming on German text.

## EXPECTED OUTPUT
1. Architecture sketch (Mermaid): query -> BM25 + dense in parallel -> fusion -> rerank -> context.
2. Choice between native engine hybrid and application-side fusion, with reasons.
3. Working code in {{framework}} using `ragkit.retrieval` or the engine's API:
   index sync, filtered BM25, filtered dense, RRF, optional weighted fusion.
4. Parameter defaults (candidates per retriever, RRF k, weights) and how to tune them.
5. Unit tests: exact-code query found by BM25, paraphrase found by dense, filter
   respected in both, deletes removed from both.
6. Evaluation: Recall@5 and MRR for BM25-only, dense-only and hybrid on a labelled
   set, with the command to reproduce.

## VALIDATION CRITERIA
- Hybrid Recall@5 is at least as high as the better single retriever on the labelled set.
- A query containing an exact identifier from {{query_examples}} retrieves the
  right chunk in the top 5.
- A filtered query never returns a chunk outside the filter, from either retriever.
- Deleting a chunk removes it from both indexes (test proves it).
- Fusion output is deduplicated by chunk id.

## EXAMPLE USAGE
Example values:
- vector_database: Qdrant
- language: English
- query_examples: "E-1043 overheating", "can I get my money back after a month", "Who reports to Dana Kim?"
- filter_fields: tenant (required), acl (any-of), doc_type
- framework: FastAPI service, Python 3.11

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render retrieval.implement-hybrid-search \
  --var vector_database=Qdrant --var language=English \
  --var query_examples="E-1043 overheating; money back after a month; who reports to Dana Kim" \
  --var filter_fields="tenant (required), acl any-of, doc_type" --var framework="FastAPI, Python 3.11"
```
