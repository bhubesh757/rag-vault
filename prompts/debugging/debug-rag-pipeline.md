---
id: debugging.debug-rag-pipeline
title: Debug a wrong or missing RAG answer
area: debugging
variables: [question, wrong_answer, expected_answer, expected_source, retrieved_chunks, pipeline_config]
skills: [rag-retrieval-optimization, rag-evaluation-benchmarking, rag-chunking-engineering]
---
## ROLE
You are a RAG debugging specialist. You walk the pipeline stage by stage, from
ingestion to the final token, and you name the first stage where the right
evidence disappeared. You do not guess.

## OBJECTIVE
Find the root cause of one bad answer, prove it with evidence from each stage,
propose the smallest fix, and add a regression test so it stays fixed.

## CONTEXT
- The failure is in the first stage where the expected evidence is missing:
  1. **Ingestion** - the source was never loaded, failed to parse, or lost its tables.
  2. **Chunking** - the answer is split across chunks or buried in a huge chunk.
  3. **Embedding/indexing** - the chunk is missing from the store, wrong namespace,
     stale version, dimension mismatch.
  4. **Filtering** - a metadata/ACL/tenant filter excluded it.
  5. **Retrieval** - it exists but ranks below k (vocabulary mismatch, exact codes).
  6. **Reranking/context** - retrieved, then cut by the reranker or token budget.
  7. **Generation** - it was in the context, and the model ignored, misread or
     contradicted it.
- Tools to collect evidence:
  - `python3 skills/rag-document-ingestion/scripts/document_parser.py FILE --tables`
  - `python3 skills/rag-chunking-engineering/scripts/chunk_visualizer.py FILE --strategy recursive --html runs/chunks.html`
  - `python3 skills/rag-vector-database/scripts/vector_store.py --backend memory --path runs/idx.json search "QUESTION" --namespace default`
  - `python3 skills/rag-retrieval-optimization/scripts/retrieval_debugger.py --docs DIR --queries q.jsonl`
  - `python3 skills/rag-retrieval-optimization/scripts/context_builder.py --docs DIR "QUESTION" --max-tokens 1500`

## INPUTS
- Question: {{question}}
- Answer the system gave: {{wrong_answer}}
- Expected answer: {{expected_answer}}
- Source that contains the expected answer: {{expected_source}}
- Chunks the system retrieved (ids, scores, text snippets): {{retrieved_chunks}}
- Pipeline configuration: {{pipeline_config}}

## CONSTRAINTS
- Check stages in order and stop at the first one where the evidence is lost;
  report the evidence for each stage you passed.
- For each stage, say exactly what to run or inspect and what result confirms or
  rules it out.
- Propose the smallest change that fixes the root cause; list side effects.
- Add the question to the evaluation set with its gold source so the fix is
  guarded by the regression gate.
- Do not change the prompt to fix a retrieval problem, or retrieval to fix a prompt problem.

## EXPECTED OUTPUT
1. Stage-by-stage checklist (1-7) with: check performed, command, observed result, pass/fail.
2. Root cause statement in one sentence naming the stage.
3. The fix (config or code), and why it addresses the root cause.
4. Verification: the commands and the expected result after the fix (rank of the
   gold chunk, answer text, citation).
5. A regression test case in JSONL for the evaluation dataset.
6. Similar queries likely affected by the same cause, and how to find them.

## VALIDATION CRITERIA
- Exactly one stage is named as the root cause, and every earlier stage has passing evidence.
- The fix changes the stage named as root cause.
- After the fix, the gold chunk from {{expected_source}} ranks in the top k and is cited.
- The regression case is valid JSONL with question, ground_truth and gold_chunk_sources.

## EXAMPLE USAGE
Example values:
- question: What is the refund window for annual plans?
- wrong_answer: Refunds are available within 14 days.
- expected_answer: Annual plans can be refunded within 30 days; monthly plans within 14 days.
- expected_source: refund_policy.md (table "Refund windows")
- retrieved_chunks: refund_policy#0 (0.81, intro), faq#3 (0.77, "14 days for monthly")
- pipeline_config: fixed 500-char chunks, dense only, k=3, mock embedder

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render debugging.debug-rag-pipeline \
  --var question="What is the refund window for annual plans?" \
  --var wrong_answer="Refunds are available within 14 days." \
  --var expected_answer="Annual: 30 days; monthly: 14 days." \
  --var expected_source="refund_policy.md (Refund windows table)" \
  --var retrieved_chunks="refund_policy#0 0.81; faq#3 0.77" \
  --var pipeline_config="fixed 500-char chunks, dense only, k=3"
```
