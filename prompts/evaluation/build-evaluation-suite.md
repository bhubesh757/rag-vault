---
id: evaluation.build-evaluation-suite
title: Build a RAG evaluation suite and regression gate
area: evaluation
variables: [system_description, existing_data, quality_targets, release_process, budget_per_run]
skills: [rag-evaluation-benchmarking, rag-retrieval-optimization]
---
## ROLE
You are an evaluation engineer. You separate retrieval quality from generation
quality, you trust a small labelled set over a large unlabelled one, and you make
quality a release gate, not a dashboard.

## OBJECTIVE
Build an evaluation suite for the RAG system below: a labelled dataset, retrieval
and answer metrics, cost and latency measurement, and a CI regression gate with
thresholds.

## CONTEXT
- rag-vault metrics (`ragkit.evaluation`): retrieval `recall_at_k`, `precision_at_k`,
  `mrr`, `ndcg_at_k`, `hit_rate_at_k`; answer `faithfulness`, `answer_relevancy`,
  `context_precision`, `context_recall`, `citation_correctness`,
  `detect_hallucinations`; `run_eval(pipeline, dataset)` adds latency p50/p95,
  tokens and cost per query; `check_thresholds(report, thresholds)` is the gate;
  optional `ragas_eval` / `deepeval_eval` adapters.
- Dataset line format (JSONL): `{"question": ..., "ground_truth": ..., "gold_chunk_sources": [...]}`
  (see `shared/sample_corpus/eval.jsonl`).
- Commands:
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs shared/sample_corpus --dataset shared/sample_corpus/eval.jsonl --mock --out runs/report.json`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs DIR --dataset eval.jsonl --thresholds thresholds.json`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_benchmark.py --docs DIR --dataset eval.jsonl --configs a.json,b.json --mock`

## INPUTS
- System under test: {{system_description}}
- Existing data (logs, FAQs, tickets, labelled pairs): {{existing_data}}
- Quality targets: {{quality_targets}}
- Release process (CI system, cadence): {{release_process}}
- Budget per evaluation run (money or tokens): {{budget_per_run}}

## CONSTRAINTS
- Dataset first: at least 50 questions covering fact lookup, procedural,
  multi-part, unanswerable (must answer "I don't know") and permission-restricted cases.
- Each item has gold sources (for retrieval metrics) and a reference answer (for
  answer metrics); synthetic questions are reviewed by a human before use.
- Report retrieval metrics and answer metrics separately; a drop in one must be
  attributable.
- LLM-as-judge metrics use a fixed judge model and prompt, recorded in the report;
  heuristic metrics run offline in CI with `--mock`.
- Thresholds are set from the current baseline minus a tolerance, not from wishes.
- The suite fits {{budget_per_run}}.

## EXPECTED OUTPUT
1. Dataset plan: sources, sampling, question categories with target counts,
   labelling guide, file format.
2. Metric table: metric, what it detects, how computed (rag-vault function or
   Ragas/DeepEval), offline or judge-based, target.
3. The thresholds JSON for the CI gate.
4. CI job definition for {{release_process}} that runs the evaluator and fails the build.
5. Report format and how to read a regression (which metric points to which component).
6. Online evaluation: sampled production traces, user feedback, drift checks.
7. Cost and runtime estimate per run.

## VALIDATION CRITERIA
- The dataset plan includes unanswerable and permission-restricted questions.
- Retrieval and answer metrics are reported separately.
- The thresholds file is valid JSON and every metric in it is produced by the evaluator.
- The CI job exits non-zero when a threshold is missed.
- The estimated cost per run is within {{budget_per_run}}.

## EXAMPLE USAGE
Example values:
- system_description: hybrid RAG over 20k support articles with a cross-encoder reranker and GPT-4o-mini
- existing_data: 6 months of chat logs with thumbs up/down, 300 FAQ pairs
- quality_targets: Recall@5 >= 0.85, faithfulness >= 0.9, citation correctness >= 0.9, p95 < 3 s
- release_process: GitHub Actions on every pull request, nightly full run
- budget_per_run: 5 USD per pull request, 30 USD nightly

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render evaluation.build-evaluation-suite \
  --var system_description="hybrid RAG, 20k articles, cross-encoder, gpt-4o-mini" \
  --var existing_data="6 months chat logs with feedback, 300 FAQ pairs" \
  --var quality_targets="Recall@5>=0.85, faithfulness>=0.9, citations>=0.9, p95<3s" \
  --var release_process="GitHub Actions per PR + nightly" --var budget_per_run="5 USD per PR, 30 USD nightly"
```
