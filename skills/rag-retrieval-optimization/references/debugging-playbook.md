# Retrieval debugging playbook

Walk the stages in order and stop at the first one where the expected evidence
is missing. Commands assume you are in the repository root.

| # | Stage | Question | How to check |
|---|---|---|---|
| 1 | Ingestion | Is the expected text in a loaded Document? | `python3 skills/rag-document-ingestion/scripts/document_loader.py FILE --json` and search for the sentence |
| 2 | Chunking | Is the answer inside one chunk, with its condition? | `python3 skills/rag-chunking-engineering/scripts/chunk_visualizer.py FILE --strategy S` |
| 3 | Indexing | Is that chunk in the store, right namespace, right model? | `python3 skills/rag-vector-database/scripts/vector_store.py --backend B --path P count`; search for a distinctive phrase |
| 4 | Filtering | Does the user's filter allow the chunk? | Compare the chunk's `tenant`/`acl` metadata with the filter |
| 5 | Retrieval | What rank does it get in dense, BM25, hybrid? | `python3 skills/rag-retrieval-optimization/scripts/retrieval_debugger.py --docs DIR --queries q.jsonl` |
| 6 | Rerank / context | Is it cut by the reranker or the token budget? | `python3 skills/rag-retrieval-optimization/scripts/context_builder.py --docs DIR "q" --max-tokens N` |
| 7 | Generation | It was in the context; did the model use it? | `python3 skills/rag-production-engineering/scripts/rag_pipeline.py --docs DIR "q" --mock` and read the citations |

## Reading `retrieval_debugger.py` output

For each query it reports the gold chunk's rank per retriever. Typical patterns:

| Pattern | Meaning | Next step |
|---|---|---|
| dense: miss, bm25: 1 | Exact-term query | Hybrid search |
| dense: 12, bm25: 15, hybrid: 9 | Retrieved but low | Reranker with 30+ candidates |
| all: miss | Not indexed, filtered out, or split by chunking | Stages 1-4 |
| reranked: 2, but answer wrong | Generation or context problem | Stage 6-7; `rag-prompt-engineering` |

## Make the fix stick

Add every debugged query to the evaluation set with its gold source, and keep
the CI threshold on Recall@k (`rag-evaluation-benchmarking`).
