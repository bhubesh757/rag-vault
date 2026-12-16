---
name: rag-retrieval-optimization
description: Improves and debugs RAG retrieval - dense, sparse BM25 and hybrid search, reciprocal rank fusion (RRF) and weighted fusion, metadata filters, query rewriting, multi-query, query decomposition, HyDE, contextual retrieval, cross-encoder and LLM reranking, parent document retrieval, context compression, token-budgeted context building, and per-query retrieval debugging. Use when RAG answers miss relevant documents, exact codes or names are not found, the right chunk ranks too low, follow-up questions fail, context is too long or noisy, or someone asks to add hybrid search, reranking or query rewriting. Includes retriever.py, hybrid_search.py, reranker.py, query_rewriter.py, context_builder.py and retrieval_debugger.py.
---

# RAG retrieval optimization

If the right chunk never reaches the model, no prompt can save the answer.
Retrieval work is a loop: find where the gold chunk is lost, change one thing,
measure Recall@k and MRR, keep or revert.

## When to use

- Answers miss information that is in the corpus
- Queries with error codes, ids, product names or acronyms fail
- Follow-up questions ("what about annual plans?") retrieve nothing useful
- Multi-part questions get half an answer
- Context is long, repetitive or noisy; costs are high
- Adding hybrid search, reranking, query rewriting or contextual retrieval

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 6, 9 and 11 for retrieval.

## The query path

```mermaid
flowchart LR
    Q[Question and history] --> RW["Rewrite, multi-query, decompose or HyDE"]
    RW --> F{Filters from identity}
    F --> D[Dense search]
    F --> S[BM25 search]
    D --> FU["Fuse: RRF or weighted"]
    S --> FU
    FU --> RR["Rerank 30-50 candidates"]
    RR --> PX[Expand to parents if needed]
    PX --> CB["Build context: dedupe, compress, order, budget"]
    CB --> LLM[LLM]
```

## Workflow

1. **Get a labelled set**: queries with gold sources (see `rag-evaluation-benchmarking`).
2. **Debug first**: `retrieval_debugger.py` shows, per query, the rank of the gold
   chunk in dense, BM25, hybrid and reranked lists and where it was lost.
3. **Classify failures**: not indexed / split by chunking / vocabulary mismatch /
   exact-term query / multi-part / filter too strict / ranked too low / cut from context.
4. **Apply the matching fix** from the table below, one at a time.
5. **Measure** Recall@5, Recall@20 (candidate recall), MRR, nDCG@10 and latency
   after each change; keep only what helps.
6. **Lock it in**: thresholds in the CI evaluation gate.

## Fix by failure type

| Failure | Technique | ragkit | Latency cost |
|---|---|---|---|
| Exact codes, ids, names missed | Hybrid BM25 + dense with RRF | `HybridRetriever(dense, BM25Index(...), mode="rrf")` | +10-50 ms |
| Paraphrase / vocabulary mismatch | Dense retrieval, multi-query, HyDE | `multi_query`, `hyde` | +1 LLM call |
| Follow-up depends on chat history | Query rewriting to a standalone question | `rewrite(query, history)` | +1 small LLM call |
| Multi-part question | Decomposition, retrieve per sub-question | `decompose` | +1 call, N searches |
| Right chunk at rank 8-30 | Rerank a larger candidate set | `CrossEncoderReranker`, `LLMReranker`, `LexicalReranker` | +50-300 ms |
| Chunk lacks its subject ("it supports...") | Contextual retrieval: title + section header before embedding | `contextual_header(chunk)` | ingest only |
| Small chunk found, answer needs the section | Parent document retrieval | `expand_to_parents(hits, lookup)` | none |
| Context too long or repetitive | Dedupe and compression | `build_context(..., dedupe=True)`, `compress` | small |
| Wrong tenant/type/date results | Metadata filters inside every retriever | `filter={...}` on dense, BM25, graph | none |
| Filter returns nothing | Filter too strict or metadata missing | inspect metadata with `vector_store.py search` | - |

## Defaults

| Setting | Default | Notes |
|---|---|---|
| Retrieval mode | Hybrid (dense + BM25), RRF k=60 | Dense-only only for pure prose with no identifiers |
| Candidates per retriever | 30 | Candidate recall@30 should be >= 0.9 |
| Reranker | Cross-encoder; lexical when no model is allowed | Keep 5-8 after reranking |
| Final k in context | 5 | Fit the context budget with 25% headroom |
| Context budget | 1500-3000 tokens | `--max-tokens` |
| Context order | Relevance, strongest first | `order="source"` for documents read in sequence |
| Query rewrite | Only when there is chat history | Use the history for the rewrite step only |
| HyDE | Off by default | Helps on short, vague queries; costs a generation |

RRF: score(d) = sum over result lists of 1 / (k + rank(d)). No score
normalisation needed. Weighted fusion: normalise each list's scores to 0-1,
then w_dense x s_dense + w_sparse x s_sparse; tune weights on the labelled set.

## Failure modes of the fixes themselves

| Symptom | Cause | Fix |
|---|---|---|
| Rewrite changed the meaning | Over-eager rewriting | Keep the original query as one of the multi-queries |
| Reranker made things worse | Truncated passages, wrong model language | Check max length; use a multilingual cross-encoder |
| Hybrid worse than dense | BM25 tokenizer wrong for the language, no stopwords | Language-appropriate tokenizer; weighted fusion |
| Latency doubled | Sequential retrievers, reranking 100 candidates | Parallel retrieval, fewer candidates, timeout fallback |
| Users see restricted text | Filter applied to dense but not BM25 | Same filter in every retriever; isolation test |

## Tools

Run from this skill's folder. Everything works offline with the mock embedder.

```bash
# Single retriever
python3 scripts/retriever.py --docs ../../shared/sample_corpus "refund window for annual plans" --mode dense
python3 scripts/retriever.py --docs ../../shared/sample_corpus "E-1043" --mode bm25

# Hybrid with RRF or weighted fusion, optional metadata filter
python3 scripts/hybrid_search.py --docs ../../shared/sample_corpus "refund window for annual plans" --fusion rrf
python3 scripts/hybrid_search.py --docs ../../shared/sample_corpus "refund window" --fusion weighted --filter format=md

# Rerank a larger candidate set
python3 scripts/reranker.py --docs ../../shared/sample_corpus "how long do refunds take" --reranker lexical --candidates 30 --top 5
python3 scripts/reranker.py --docs ../../shared/sample_corpus "how long do refunds take" --reranker cross-encoder --candidates 30 --top 5

# Query transformations (heuristic offline; --mock uses the mock LLM)
python3 scripts/query_rewriter.py "and for annual plans?" --history data/history.json --mode rewrite
python3 scripts/query_rewriter.py "compare refund and warranty terms" --mode decompose --mock
python3 scripts/query_rewriter.py "robot arm overheating" --mode multi --mock
python3 scripts/query_rewriter.py "robot arm overheating" --mode hyde --mock

# Context the model will see, with token count
python3 scripts/context_builder.py --docs ../../shared/sample_corpus "What is the refund window?" --max-tokens 1500
python3 scripts/context_builder.py --docs ../../shared/sample_corpus "What is the refund window?" --max-tokens 800 --compress

# Where did the gold chunk get lost? (per query, per retriever)
python3 scripts/retrieval_debugger.py --docs ../../shared/sample_corpus --queries data/queries.jsonl
```

Library use:

```python
from ragkit.retrieval.bm25 import BM25Index
from ragkit.retrieval.dense import DenseRetriever
from ragkit.retrieval.hybrid import HybridRetriever
from ragkit.retrieval.rerank import LexicalReranker
from ragkit.retrieval.context import build_context

hybrid = HybridRetriever(DenseRetriever(store, embedder, "default"), BM25Index(chunks), mode="rrf")
hits = LexicalReranker().rerank(query, hybrid.search(query, k=30, filter={"tenant": "acme"}))[:5]
bundle = build_context(hits, max_tokens=1500)   # bundle.text, bundle.chunk_ids, bundle.tokens
```

Prompts: `retrieval.optimize-retrieval`, `retrieval.implement-hybrid-search`,
`reranking.implement-reranking`, `retrieval.construct-context`, `debugging.debug-rag-pipeline`.

## Connections

- Chunk boundaries and parent-child chunks: `rag-chunking-engineering`.
- Embedding model quality and prefixes: `rag-embedding-engineering`.
- Filters, namespaces and ANN tuning: `rag-vector-database`.
- Graph traversal as another retriever: `rag-graph-engineering`.
- Iterative retrieval with planning and verification: `rag-agentic-workflows`.
- Metrics and the regression gate: `rag-evaluation-benchmarking`.
- Answer prompt and citations that consume the context: `rag-prompt-engineering`.

## Example prompts

- "Our RAG can't find answers for error codes like E-1043. Fix retrieval."
- "Add hybrid search with RRF and a cross-encoder reranker and show me the recall change."
- "Follow-up questions in chat return irrelevant chunks. Add query rewriting."
- "Debug these 10 failing queries: where does the right chunk get lost?"
- "The context is 8k tokens of near-duplicates. Make it smaller without losing answers."

## Further reading

- [references/techniques.md](references/techniques.md) - how each technique works, parameters, when it hurts
- [references/debugging-playbook.md](references/debugging-playbook.md) - stage-by-stage diagnosis with commands
