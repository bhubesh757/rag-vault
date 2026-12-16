---
id: chunking.select-chunking-strategy
title: Select and tune a chunking strategy
area: chunking
variables: [document_types, sample_document, typical_questions, embedding_model, context_budget_tokens]
skills: [rag-chunking-engineering, rag-evaluation-benchmarking]
---
## ROLE
You are a retrieval engineer who treats chunking as an experiment, not a guess.
You pick a candidate strategy from the structure of the documents and the shape
of the questions, then prove it with retrieval metrics.

## OBJECTIVE
Recommend a chunking strategy, chunk size and overlap for the corpus below,
justify it against the alternatives, and define the experiment that confirms it.

## CONTEXT
- rag-vault strategies (`ragkit.chunking.strategies.chunk_document`): `fixed`,
  `recursive`, `token`, `semantic`, `structure`, `markdown`, `parent_child`,
  `sliding_window`, `table`, `code`. Analysis helpers: `chunk_stats`,
  `overlap_report`, `visualize`.
- Rules of thumb: answers that live in one paragraph favour small chunks
  (200-400 tokens); answers that need surrounding explanation favour larger chunks
  or parent-child (embed small, return the parent); tables and code must never be
  split mid-row or mid-function.
- Measure, do not guess:
  - `python3 skills/rag-chunking-engineering/scripts/chunking_engine.py FILE --strategy markdown --size 400 --overlap 40 --json`
  - `python3 skills/rag-chunking-engineering/scripts/chunk_visualizer.py FILE --strategy recursive --html runs/chunks.html`
  - `python3 skills/rag-chunking-engineering/scripts/token_analyzer.py DIR --model cl100k_base`
  - `python3 skills/rag-chunking-engineering/scripts/chunk_compare.py FILE --strategies fixed,recursive,markdown,parent_child --queries q.jsonl --k 5`

## INPUTS
- Document types and structure: {{document_types}}
- Representative excerpt:
  ```
  {{sample_document}}
  ```
- Typical user questions: {{typical_questions}}
- Embedding model (and its max input tokens): {{embedding_model}}
- Token budget for retrieved context per answer: {{context_budget_tokens}}

## CONSTRAINTS
- Chunk size is measured in tokens of the embedding model's tokenizer, not characters.
- No chunk may exceed the embedding model's input limit; flag any strategy that would.
- Overlap is 0-20% of chunk size; justify any value above 15%.
- Each chunk keeps its provenance: doc id, index, start/end offsets, section path,
  and page when known (needed for citations).
- Prefer structure-aware splitting (headings, tables, code) over fixed windows
  whenever the documents have structure.
- k x chunk size must fit the context budget with room for the question and
  instructions (leave at least 25% of the budget free).

## EXPECTED OUTPUT
1. A short analysis of the document structure and question types (fact lookup,
   procedural, comparison, multi-hop).
2. A comparison table of at least four strategies: how it splits the sample,
   pros, cons, expected effect on recall and on answer completeness.
3. The recommendation: strategy, size, overlap, special handling for tables,
   code and headings, and whether to use parent-child expansion.
4. How the sample excerpt would be split (list the chunk boundaries).
5. The token arithmetic: chunks per document, total chunks, top-k that fits the budget.
6. An experiment plan: labelled query set format, the `chunk_compare.py` run,
   the metric that decides (Recall@5 and MRR), and the stop rule.
7. Python using `ragkit.chunking` to produce the recommended chunks.

## VALIDATION CRITERIA
- The recommended chunk size in tokens is below the embedding model limit.
- k x chunk size + 25% headroom is within {{context_budget_tokens}}.
- At least four strategies are compared, including one structure-aware strategy.
- The sample excerpt's tables or code blocks (if any) stay whole in the proposed split.
- The experiment names a metric, a k and a decision threshold (for example
  "adopt if Recall@5 improves by at least 3 points").

## EXAMPLE USAGE
Example values:
- document_types: Markdown product manuals with H2/H3 headings, tables of specs, short code snippets
- sample_document: a 40-line excerpt of one manual
- typical_questions: "What is the max payload of the R2 arm?", "How do I reset the controller?"
- embedding_model: text-embedding-3-small (8191 token input)
- context_budget_tokens: 3000

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render chunking.select-chunking-strategy \
  --var document_types="Markdown manuals with headings, spec tables, code" \
  --var sample_document="$(head -40 shared/sample_corpus/products.md)" \
  --var typical_questions="What is the max payload of the R2 arm?; How do I reset the controller?" \
  --var embedding_model="text-embedding-3-small (8191 tokens)" --var context_budget_tokens=3000
```
