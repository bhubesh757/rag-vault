# Chunking strategy details

All strategies are `ragkit.chunking.strategies.chunk_document(doc, strategy, **opts)`.
Common options: `size` and `overlap` (characters for `fixed`/`recursive`/`sliding_window`,
tokens for `token`). Check `chunking_engine.py --list` for each strategy's options.

## fixed
Window of `size` characters, step `size - overlap`. Deterministic and fast. Use as
the baseline every other strategy must beat.

## recursive
Try separators in order (`\n\n`, `\n`, sentence end, space) and recurse into any
piece still larger than `size`; merge small neighbours up to `size`. Respects
paragraphs and sentences when it can. Default for prose.

## token
Like fixed, but counts tokens with `ragkit.tokens.count_tokens` (tiktoken when
installed, otherwise a regex estimate). Use when a hard token limit matters more
than boundaries.

## semantic
Split into sentences, embed them, and start a new chunk where the cosine similarity
between neighbouring sentences (or windows of sentences) drops below a threshold
(a percentile of all drops, for example the 90th percentile, adapts to each document).
Enforce min and max sizes so a run of dissimilar sentences does not make tiny chunks.
Costs one embedding per sentence at ingest.

## structure
Uses `ragkit.ingestion.parser.parse_structure`: each section (heading + body),
table and code block is a unit; oversize units are split recursively; tiny
neighbours are merged within the same section. Section path goes to metadata.

## markdown
Splits on `#`..`######` headings. Metadata `section` holds the heading path
(`Refunds > Annual plans`). Long sections are split recursively; the heading path
is repeated as a contextual header in each piece.

## parent_child
Parents: sections (or large windows, 1000-2000 tokens) with ids `doc#p0..`.
Children: small chunks (150-400 tokens) with `parent_id` set. Embed and search
children; at query time `ragkit.retrieval.context.expand_to_parents` swaps hits for
their parents (deduplicated). Precise matching, complete context.

## sliding_window
Fixed windows with large overlap (25-50%). Raises recall for answers that straddle
boundaries at the cost of near-duplicate chunks; dedupe at context-building time.

## table
Detects Markdown/HTML/CSV tables. A table under the size limit is one chunk
(Markdown, header included). Larger tables become row groups with the header
repeated, plus the table caption/section as a header line. Text around tables is
chunked recursively.

## code
Splits on top-level `def`/`class` (Python) or braces/blank-line blocks for other
languages, keeping docstrings and decorators with their function. Imports and
module docstrings form their own chunk.

## Contextual chunk headers (contextual retrieval)

Prepend a short header to each chunk before embedding, for example
`Title: Refund policy | Section: Annual plans`. Chunks that say "it" or "this plan"
become retrievable. `ragkit.retrieval.context.contextual_header(chunk)` builds it;
LLM-written chunk summaries are the expensive variant.

## Choosing size with data

Run `chunk_compare.py` with sizes as separate experiments (for example recursive
at 300, 500, 800). Plot Recall@5 against total chunks: pick the knee, not the max.
