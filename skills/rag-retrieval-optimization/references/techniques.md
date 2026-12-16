# Retrieval techniques

## Dense retrieval
Embed the query with the same model as the chunks; cosine top-k from the vector
store (`DenseRetriever`). Strong on paraphrase and meaning; weak on rare tokens,
exact identifiers, numbers and new jargon.

## Sparse / BM25
`BM25Index(chunks, k1=1.5, b=0.75)`: term frequency saturation (k1) and length
normalisation (b). Strong on exact terms, ids, codes and names; blind to synonyms.
Use a tokenizer and stopword list for the corpus language.

## Hybrid and fusion
- **RRF** (`reciprocal_rank_fusion(lists, k=60)`): rank-based, robust, no tuning.
  Larger k flattens the advantage of top ranks.
- **Weighted** (`weighted_fusion(lists, weights)`): min-max normalise scores per list,
  weight and sum. Can beat RRF when tuned on labelled data; brittle when score
  distributions drift.
- Always dedupe by chunk id and keep which retrievers found each chunk (debugging).

## Metadata filters
Equality and any-of filters passed to every retriever (dense, BM25, graph).
Derive tenant and ACL filters from the authenticated identity
(`ragkit.security.acl.filter_for_user`). Never filter after generation.

## Query rewriting
`rewrite(query, history, llm)`: turn "and for annual plans?" into "What is the
refund window for annual plans?". Use chat history only here, not in retrieval
directly. Heuristic fallback without an LLM: append salient nouns from the last turn.

## Multi-query
`multi_query(query, n=3, llm)`: generate paraphrases, retrieve for each, fuse with
RRF. Raises recall on vague queries; multiplies search calls. Keep the original query in the set.

## Decomposition
`decompose(query, llm)`: split "Compare the refund policy and the warranty for the R2"
into sub-questions; retrieve per sub-question; build one context with sections.
Use for comparisons and multi-part questions; see agentic RAG for iterative versions.

## HyDE
`hyde(query, llm)`: generate a hypothetical answer and embed that instead of the
question. Helps short or vague queries in a specialised domain. Risk: the model's
hallucinated answer steers retrieval toward wrong content; evaluate before enabling.

## Contextual retrieval
Prepend document title and section path (or an LLM-written one-line context) to
each chunk before embedding and BM25 indexing (`contextual_header`). Fixes chunks
that only make sense with their heading. Ingest-time cost only.

## Reranking
- `LexicalReranker`: term overlap scoring; zero dependencies; a baseline.
- `CrossEncoderReranker(model)`: joint query-passage scoring (ms-marco MiniLM,
  bge-reranker). Big precision gain; one forward pass per candidate.
- `LLMReranker(llm)`: an LLM scores or orders candidates; best quality on nuanced
  relevance, highest cost and latency.
Rerank 20-50 candidates; keep 5-8. Fall back to first-stage order on timeout.

## Parent document retrieval
Search small child chunks, return their parent sections
(`expand_to_parents(hits, parent_lookup)`); dedupe parents. Precision of small
chunks, completeness of large ones; costs context tokens.

## Context compression
`compress(hits, query)` keeps the sentences most related to the query. Cuts tokens
30-70%. Never paraphrase evidence; quotes for citations must stay verbatim.

## Context building
`build_context(hits, max_tokens, dedupe, order)`: dedupe overlapping chunks, order
by relevance (or source order for narratives), label each chunk `[chunk_id]`, stop
at the token budget. Put the strongest evidence first; models under-use the middle
of long contexts.
