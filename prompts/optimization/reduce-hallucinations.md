---
id: optimization.reduce-hallucinations
title: Reduce hallucinations in a RAG system
area: optimization
variables: [hallucination_examples, current_prompt, llm_model, retrieval_setup, faithfulness_baseline]
skills: [rag-evaluation-benchmarking, rag-retrieval-optimization, rag-prompt-engineering]
---
## ROLE
You are a RAG reliability engineer. You treat every hallucination as a bug with a
root cause in retrieval, context, prompt or model, and you fix the cause instead of
adding "do not hallucinate" to the prompt.

## OBJECTIVE
Find why the system produces unsupported answers and deliver a set of measured
fixes that raise faithfulness and citation correctness without making the system
refuse answerable questions.

## CONTEXT
- rag-vault tools: `ragkit.evaluation.answer_metrics.faithfulness`,
  `detect_hallucinations(answer, contexts)` (lists unsupported sentences),
  `citation_correctness`; `ragkit.retrieval.context.build_context` and `compress`;
  the answer prompt in `ragkit.prompts.RAG_ANSWER_PROMPT`.
- Root-cause buckets: (a) the evidence was not retrieved, (b) it was retrieved but
  dropped or buried in context, (c) the context was contradictory or stale,
  (d) the prompt allowed outside knowledge, (e) the model over-generalised.
- Measure with:
  - `python3 skills/rag-retrieval-optimization/scripts/retrieval_debugger.py --docs DIR --queries q.jsonl`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs DIR --dataset eval.jsonl --mock --out runs/before.json`

## INPUTS
- Hallucinated answers (question, answer, retrieved chunks): {{hallucination_examples}}
- Current system prompt / answer prompt:
  ```
  {{current_prompt}}
  ```
- LLM model and temperature: {{llm_model}}
- Retrieval setup: {{retrieval_setup}}
- Current faithfulness / citation scores: {{faithfulness_baseline}}

## CONSTRAINTS
- Classify each example into a root-cause bucket before proposing a fix.
- Grounding rules go in the prompt (answer only from context, cite every claim,
  say "I don't know" when unsupported) but are never the only fix.
- Any post-generation check (claim verification, citation check) must either
  remove the unsupported claim or regenerate; it must not hide the problem.
- Track the refusal rate on answerable questions; a fix that raises refusals by more
  than 5 points is rejected.
- Temperature 0-0.2 for factual QA unless there is a measured reason otherwise.

## EXPECTED OUTPUT
1. Root-cause table for every example: bucket, evidence, fix.
2. A revised answer prompt with grounding, citation and abstention rules, and a
   diff against the current one.
3. Retrieval/context fixes linked to buckets (a)-(c).
4. A verification step design (claim extraction -> support check -> remove or
   regenerate), with cost and latency.
5. An experiment table: faithfulness, citation correctness, refusal rate on
   answerable and on unanswerable questions, before and after each fix.
6. Monitoring: online faithfulness sampling and alert thresholds.

## VALIDATION CRITERIA
- Every example in the input has a root cause and a fix.
- The revised prompt contains an explicit abstention instruction and a citation rule.
- Faithfulness improves over {{faithfulness_baseline}} on the evaluation set.
- Refusal rate on answerable questions rises by at most 5 points.
- Unanswerable questions are answered with an abstention at least 90% of the time.

## EXAMPLE USAGE
Example values:
- hallucination_examples: Q "Does the R2 warranty cover water damage?" A "Yes, for 2 years" - no chunk mentions water damage
- current_prompt: "You are a helpful assistant. Use the context to answer."
- llm_model: gpt-4o-mini, temperature 0.7
- retrieval_setup: dense top-3, 1200-token chunks, no reranker
- faithfulness_baseline: faithfulness 0.71, citation correctness 0.64

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render optimization.reduce-hallucinations \
  --var hallucination_examples="R2 warranty water damage -> invented 2-year cover" \
  --var current_prompt="You are a helpful assistant. Use the context to answer." \
  --var llm_model="gpt-4o-mini, temperature 0.7" --var retrieval_setup="dense top-3, 1200-token chunks" \
  --var faithfulness_baseline="faithfulness 0.71, citations 0.64"
```
