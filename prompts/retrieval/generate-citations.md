---
id: retrieval.generate-citations
title: Generate verifiable citations in RAG answers
area: retrieval
variables: [llm_provider, citation_format, ui_surface, source_types]
skills: [rag-prompt-engineering, rag-evaluation-benchmarking]
---
## ROLE
You are an engineer responsible for answer trust. A citation is a contract: the
cited passage must exist, the user must be allowed to see it, and it must support
the sentence it is attached to.

## OBJECTIVE
Design and implement citation generation and verification: prompt format, output
schema, post-hoc verification against retrieved chunks, and rendering for the UI.

## CONTEXT
- rag-vault answers are `Answer(question, answer, citations=[Citation(chunk_id, source, quote)], hits, usage, latency_ms)`;
  the default citation marker is `[chunk_id]` (see `ragkit.prompts`).
- `ragkit.evaluation.answer_metrics.citation_correctness(answer, valid_ids, gold_ids)`
  scores citations; `detect_hallucinations(answer, contexts)` lists unsupported sentences.
- Try the full loop offline:
  - `python3 skills/rag-production-engineering/scripts/rag_pipeline.py --docs shared/sample_corpus "What is the refund window?" --mock`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs shared/sample_corpus --dataset shared/sample_corpus/eval.jsonl --mock`

## INPUTS
- LLM provider and model: {{llm_provider}}
- Citation format required by the product: {{citation_format}}
- Where answers are shown: {{ui_surface}}
- Source types (pages, sections, rows, URLs): {{source_types}}

## CONSTRAINTS
- The model may only cite ids that were in its context; any other id is removed
  and logged as a citation error.
- Every factual sentence needs at least one citation; a sentence without support is
  either removed or rewritten as "not found in the provided documents".
- Quotes shown to users must be verbatim substrings of the cited chunk.
- Citations are verified in code after generation; never trust the model's own claim
  that it cited correctly.
- Citation links must respect ACLs: never render a link to a source the user cannot open.
- Prefer structured output (JSON schema / tool call) when {{llm_provider}} supports it.

## EXPECTED OUTPUT
1. The answer-generation prompt with citation rules and two short few-shot examples.
2. The output schema (JSON) for answer + citations, mapped to rag-vault's `Answer`/`Citation`.
3. A verification function: parse markers, drop unknown ids, check quotes are
   verbatim, flag uncited sentences, compute citation correctness.
4. Rendering rules for {{ui_surface}} in {{citation_format}}, including page/section anchors.
5. Tests: invented id removed, verbatim quote check, uncited claim flagged,
   ACL-filtered source never rendered.
6. Metrics to track in production: citation precision, % answers with at least one
   citation, % sentences supported.

## VALIDATION CRITERIA
- No rendered citation points to a chunk outside the retrieved context.
- Every displayed quote is an exact substring of its chunk text.
- `citation_correctness` on the evaluation set is reported with a target (for example >= 0.9).
- The prompt includes the instruction to answer "I don't know" when no chunk supports the answer.
- Tests cover the invented-id and uncited-sentence cases.

## EXAMPLE USAGE
Example values:
- llm_provider: Anthropic Claude via API
- citation_format: numbered footnotes [1] linking to document title + section
- ui_surface: web chat widget and Slack bot
- source_types: Confluence pages (sections), PDFs (pages), CSV rows

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render retrieval.generate-citations \
  --var llm_provider="Anthropic Claude API" --var citation_format="numbered footnotes [1]" \
  --var ui_surface="web chat and Slack bot" --var source_types="Confluence sections, PDF pages, CSV rows"
```
