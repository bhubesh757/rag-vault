---
name: rag-chunking-engineering
description: Selects, tunes and tests chunking strategies for RAG - fixed, recursive, token, semantic, structure-aware, markdown heading, parent-child, sliding window, table-aware and code-aware chunking - with chunk visualization, chunk size and overlap comparison, token analysis and retrieval-quality comparison between strategies. Use when someone asks how to chunk or split documents, what chunk size or overlap to use, why answers are cut off or missing context, why tables or code get split, or wants to compare chunking strategies with recall@k. Includes chunking_engine.py, chunk_visualizer.py, token_analyzer.py and chunk_compare.py.
---

# RAG chunking engineering

Chunking decides what the retriever can find and what the model can read. Too
large and the embedding blurs several topics together; too small and the answer
loses the sentence that explains it. There is no universal size: pick a
candidate from the document structure and the question types, then measure.

## When to use

- Choosing a strategy, chunk size and overlap for a new corpus
- Answers miss the qualifying sentence, or cite a chunk that is mostly noise
- Tables, code or lists are split in the middle
- Comparing strategies with numbers before re-indexing
- Estimating chunk counts, tokens and embedding cost

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 6 and 9 for chunking.

## Workflow

1. **Look at the documents**: structure (headings, tables, code), average length,
   how answers are laid out. `token_analyzer.py` gives token counts and cost.
2. **Look at the questions**: fact lookup, procedure, comparison, multi-hop.
   Short factual answers favour small chunks; explanations favour larger chunks or parent-child.
3. **Pick two to four candidates** from the decision table.
4. **Visualize** each on a real document (`chunk_visualizer.py --html`) and read the
   boundaries. Fix obvious breakage (split tables, orphan headings) first.
5. **Compare** on a labelled query set (`chunk_compare.py`): stats, overlap and
   Recall@k per strategy.
6. **Choose** the strategy with the best Recall@k that fits the context budget;
   break ties with fewer chunks (cheaper).
7. **Record** strategy, size, overlap and tokenizer in the config; changing any of
   them means a re-index (see `rag-embedding-engineering`).

```mermaid
flowchart LR
    D[Document] --> S{Has structure?}
    S -->|headings| MD[markdown or structure]
    S -->|tables| TB[table-aware]
    S -->|code| CD[code-aware]
    S -->|plain prose| RC[recursive or semantic]
    MD --> PC{Answers need surrounding context?}
    RC --> PC
    PC -->|yes| PCH[parent_child: embed small, return parent]
    PC -->|no| OUT[Chunks with ids, offsets, section, page]
    PCH --> OUT
    TB --> OUT
    CD --> OUT
```

## Strategies

| Strategy | How it splits | Best for | Weakness |
|---|---|---|---|
| `fixed` | Every N characters | Baselines, uniform logs | Cuts sentences and tables |
| `recursive` | Paragraph -> line -> sentence -> word until it fits | Default for prose | Ignores heading semantics |
| `token` | Every N tokens of the model tokenizer | Strict token limits | Same as fixed, in tokens |
| `semantic` | Breaks where adjacent sentence similarity drops | Long unstructured text, transcripts | Slower; uneven sizes |
| `structure` | Parsed sections, tables and code blocks as units | DOCX, HTML, mixed docs | Needs good parsing |
| `markdown` | Heading hierarchy; section path kept as metadata | Markdown, wikis, docs sites | Very long sections need a second split |
| `parent_child` | Small child chunks for search, parent section for context | Manuals, policies, long answers | Two levels to store; more context tokens |
| `sliding_window` | Fixed windows with large overlap | Dense text where answers straddle boundaries | Many near-duplicate chunks |
| `table` | Keeps tables whole, or one row per chunk with headers | Spec sheets, price lists, CSV | Wide tables exceed limits |
| `code` | Function/class boundaries | Source code, notebooks, config | Language-specific |

Chunk ids are `"{doc_id}#{index}"`; parent chunks are `"{doc_id}#p{n}"`. Every chunk
keeps `start`/`end` offsets plus `section` and `page` metadata when known, for citations.

## Size and overlap defaults

| Content | Size (tokens) | Overlap | Strategy |
|---|---|---|---|
| FAQ, short facts | 150-300 | 0-10% | markdown / recursive |
| Policies, manuals | 300-600 (child) / 1000-2000 (parent) | 10% | parent_child or markdown |
| Narrative, reports | 400-800 | 10-15% | recursive or semantic |
| Transcripts, chat logs | 300-500 | 15-20% | semantic or sliding_window |
| Tables | whole table if < 800, else row groups | 0 | table |
| Code | one function or class | 0 | code |

Rules: measure in the embedding model's tokens; never exceed its input limit;
overlap above 20% mostly adds duplicates; k x chunk size must fit the context
budget with 25% headroom.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Answer missing its condition ("only for annual plans") | Boundary cut the sentence off | Larger chunk, overlap, or parent_child |
| Top hit is a heading with no content | Heading split from its body | markdown/structure strategy keeps heading with section |
| Wrong number from a table | Table split or flattened | `table` strategy; repeat headers per row group |
| Same text retrieved 3 times | Heavy overlap or sliding window | Lower overlap; dedupe in context building |
| Embedding truncated silently | Chunk exceeds model input | `token_analyzer.py`; enforce max tokens |
| Good recall, poor answers | Chunks too small for the model to understand | parent_child expansion at query time |

## Tools

Run from this skill's folder.

```bash
# List strategies, then chunk a file
python3 scripts/chunking_engine.py --list
python3 scripts/chunking_engine.py ../../shared/sample_corpus/refund_policy.md --strategy markdown
python3 scripts/chunking_engine.py ../../shared/sample_corpus/refund_policy.md --strategy recursive --size 500 --overlap 50 --json

# See the boundaries (terminal, or colour-coded HTML)
python3 scripts/chunk_visualizer.py ../../shared/sample_corpus/refund_policy.md --strategy recursive
python3 scripts/chunk_visualizer.py ../../shared/sample_corpus/refund_policy.md --strategy parent_child --html runs/chunks.html

# Token counts and embedding cost for a corpus
python3 scripts/token_analyzer.py ../../shared/sample_corpus --model cl100k_base --price-per-1k 0.0001

# Compare strategies: stats, overlap and recall@k on labelled queries
python3 scripts/chunk_compare.py ../../shared/sample_corpus/refund_policy.md --strategies fixed,recursive,markdown --queries data/queries.jsonl --k 5
```

`queries.jsonl` lines look like `{"query": "...", "answer_contains": "..."}`; a
query counts as found when a top-k chunk contains the expected text.

Library use:

```python
from ragkit.chunking.strategies import chunk_document, STRATEGIES
from ragkit.chunking.analysis import chunk_stats, overlap_report, visualize

chunks = chunk_document(doc, "markdown", size=400, overlap=40)
print(chunk_stats(chunks))
```

Prompt: `chunking.select-chunking-strategy`.

## Connections

- Input comes from `rag-document-ingestion` (keep its `section`, `page`, `tables` metadata).
- Output goes to `rag-embedding-engineering`; token limits come from the embedding model.
- Parent expansion and contextual headers at query time: `rag-retrieval-optimization`.
- Hierarchical RAG pattern: `rag-architecture-design`.
- Decide with metrics: `rag-evaluation-benchmarking`.

## Example prompts

- "What chunk size and overlap should we use for our product manuals?"
- "Show me how this policy document gets split with recursive vs markdown chunking."
- "Our spec tables are being split. Make chunking table-aware."
- "Compare fixed, recursive and parent-child chunking on these 50 questions."
- "How many chunks and tokens will 20k PDFs produce, and what will embedding cost?"

## Further reading

- [references/strategy-details.md](references/strategy-details.md) - algorithm of each strategy, parameters, semantic chunking thresholds, contextual chunk headers
