---
name: rag-evaluation-benchmarking
description: Measures and benchmarks RAG quality, speed and cost - retrieval metrics (Recall@K, Precision@K, MRR, nDCG, hit rate), answer metrics (faithfulness, answer relevancy, context precision, context recall, citation correctness, hallucination detection), latency p50/p95, tokens and cost per query, Ragas and DeepEval adapters, evaluation dataset design, config comparisons and CI regression gates. Use when someone asks whether a RAG change helped, how good a RAG system is, how to build an eval set or golden dataset, how to compare chunking, embedding, retrieval or prompt configurations, how to catch hallucinations, or how to block regressions before release. Includes rag_evaluator.py and rag_benchmark.py.
---

# RAG evaluation and benchmarking

Without a labelled dataset and a number, every RAG change is a guess. This skill
turns "it feels better" into Recall@5 went from 0.71 to 0.86, faithfulness held
at 0.93, p95 latency rose 120 ms and cost per query fell 18%.

## When to use

- Before tuning anything: build the evaluation set and get a baseline
- After a change to chunking, embeddings, retrieval, reranking, prompt or model
- Comparing two or more configurations side by side
- Answers look plausible but are unsupported (hallucination checks)
- Adding a quality gate to CI so regressions cannot ship
- Reporting quality, latency and cost per query to stakeholders

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in step 11
> (evaluate) and the CI gate of step 12.

## The evaluation loop

```mermaid
flowchart LR
    DS[("Eval dataset: question, ground truth, gold sources")] --> RUN[Run pipeline per question]
    CFG[Config under test] --> RUN
    RUN --> RM["Retrieval metrics: Recall@K, Precision@K, MRR, nDCG"]
    RUN --> AM["Answer metrics: faithfulness, relevancy, context P/R, citations"]
    RUN --> SM["System metrics: latency p50/p95, tokens, cost"]
    RM --> REP[Report JSON]
    AM --> REP
    SM --> REP
    REP --> GATE{"Thresholds met?"}
    GATE -->|yes| SHIP[Merge or release]
    GATE -->|no| FIX[Diagnose the failing stage]
    FIX --> CFG
```

## Metrics

| Layer | Metric | Question it answers | Typical target |
|---|---|---|---|
| Retrieval | Recall@K | Did any gold chunk reach the top K? | >= 0.85 at K=5 |
| Retrieval | Precision@K | How much of the top K is relevant? | >= 0.4 at K=5 |
| Retrieval | MRR | How high is the first gold chunk? | >= 0.7 |
| Retrieval | nDCG@K | Is the ranking order good (graded relevance)? | >= 0.75 |
| Retrieval | Hit rate@K | Fraction of questions with at least one gold hit | >= 0.9 |
| Answer | Faithfulness | Are the answer's claims supported by the context? | >= 0.9 |
| Answer | Answer relevancy | Does the answer address the question? | >= 0.8 |
| Answer | Context precision | Are the relevant chunks ranked above the noise? | >= 0.7 |
| Answer | Context recall | Does the context contain the ground truth? | >= 0.85 |
| Answer | Citation correctness | Are cited ids real, in context and gold? | >= 0.95 valid, >= 0.8 gold |
| Answer | Hallucinations | Which sentences have no support? | 0 high-risk per answer |
| System | Latency p50 / p95 | How fast end to end? | SLO, e.g. p95 < 3 s |
| System | Tokens in / out | What drives cost? | Context <= budget |
| System | Cost per query | Money per answer | Budget / expected QPS |

Formulas, edge cases and heuristic vs LLM-judge scoring:
[references/metrics.md](references/metrics.md).

**Read the layers in order.** Low recall means a retrieval problem: fix it before
touching the prompt. Good recall with low faithfulness means a generation problem
(prompt, context order, model). Good faithfulness with low citation correctness
means the citation format or the post-check.

## Workflow

1. **Build the dataset** (JSONL, one case per line, see below): 50 cases to start,
   200+ before a release gate. Stratify by question type: single fact, multi-part,
   exact code or id, comparison, multi-hop, unanswerable.
2. **Baseline**: run `rag_evaluator.py` on the current config, save the report.
3. **Change one thing** (chunking, embedding, k, reranker, prompt, model).
4. **Compare**: `rag_benchmark.py` with both configs on the same dataset.
5. **Diagnose** regressions per question, not only on averages: worst 10 cases.
6. **Gate**: commit `thresholds.json`; CI runs the evaluator and fails on exit 1.
7. **Refresh** the dataset monthly from real (anonymised) queries and failures.

## Dataset format

```json
{"question": "How long do customers have to return unopened hardware?", "ground_truth": "Unopened hardware can be returned within 30 days of delivery for a full refund.", "gold_chunk_sources": ["refund_policy.md"]}
```

| Field | Required | Use |
|---|---|---|
| `question` | yes | Sent to the pipeline as is |
| `ground_truth` | yes for answer metrics | Context recall, relevancy, correctness |
| `gold_chunk_sources` | yes for retrieval metrics | Source files that hold the answer |
| `gold_chunk_ids` | optional | Exact chunk ids when sources are too coarse |
| `type`, `tags` | optional | Slice the report by question type |
| `answerable: false` | optional | The right answer is "I don't know" |

The shared sample is `shared/sample_corpus/eval.jsonl`. Building and versioning
datasets, synthetic generation and labelling rules:
[references/datasets-and-gates.md](references/datasets-and-gates.md).

## Regression gate

A thresholds file maps report metrics to limits. Quality metrics are minimums;
latency and cost are maximums. The evaluator exits 1 when any limit is broken, so
CI fails the build.

```json
{"recall": 0.8, "mrr": 0.6, "faithfulness": 0.85, "citation_correctness": 0.9, "latency_p95_ms": 3000, "cost_per_query_usd": 0.01}
```

Key names must match the metric names in the report: run the evaluator once with
`--out report.json` and copy the keys you want to gate. The skill's
`data/` folder has a working thresholds file to start from.

Gate rules that hold up:

- Gate on the metrics that map to user harm: recall, faithfulness, citations, p95.
- Leave 2-3 points of headroom below the baseline; mock-mode CI gates logic, a
  nightly job with the real models gates quality.
- Never lower a threshold in the same change that causes the drop.

## Ragas and DeepEval

ragkit's metrics are heuristic and offline (token and claim overlap), so they run
in CI with no key. For LLM-judged scores, `ragkit.evaluation.benchmark` has
optional adapters `ragas_eval(...)` and `deepeval_eval(...)`: the same dataset
and pipeline outputs are converted to each framework's format. Install the
package only where you need it; a missing package exits 3 with the
`pip install` line. Mapping, cost and caveats:
[references/ragas-deepeval.md](references/ragas-deepeval.md).

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Metrics great, users unhappy | Dataset does not look like real traffic | Sample real queries; add failing user questions |
| Recall@5 jumps after re-chunking, answers same | Gold labelled by source, new chunks are bigger | Also track Precision@K and context tokens |
| Scores swing between runs | LLM judge or generation is non-deterministic | Temperature 0, fixed seed, average 3 runs, mock in CI |
| Faithfulness high, answer wrong | Context itself is wrong or outdated | Check context recall and source freshness |
| Every answer "I don't know" scores well | No unanswerable vs answerable balance | Include both; score abstention separately |
| Gate flaky in CI | Thresholds at the baseline, tiny dataset | Headroom, 100+ cases, bootstrap confidence intervals |
| Cost per query wrong | Price table outdated | Update prices in the config, not in code |

## Tools

Run from this skill's folder. `--mock` uses the mock embedder and LLM: offline,
deterministic, no key.

```bash
# Evaluate one pipeline on a dataset; print metrics, write the JSON report
python3 scripts/rag_evaluator.py --docs ../../shared/sample_corpus --dataset ../../shared/sample_corpus/eval.jsonl --mock
python3 scripts/rag_evaluator.py --docs ../../shared/sample_corpus --dataset ../../shared/sample_corpus/eval.jsonl --mock --out runs/report.json

# Same, with the regression gate: exit 1 when a threshold is broken
python3 scripts/rag_evaluator.py --docs ../../shared/sample_corpus --dataset ../../shared/sample_corpus/eval.jsonl --mock --thresholds data/thresholds.json --out runs/report.json

# Compare configurations (RAGConfig JSON files) on the same dataset
python3 scripts/rag_benchmark.py --docs ../../shared/sample_corpus --dataset ../../shared/sample_corpus/eval.jsonl --configs data/config_a.json,data/config_b.json --mock
```

Expected output: a metrics table (recall, precision, MRR, nDCG, faithfulness,
relevancy, context precision and recall, citation correctness, latency p50/p95,
tokens, cost per query) and, for `rag_benchmark.py`, one column per config with
the winner per metric. Exit codes: 0 ok, 1 threshold failed, 2 bad input,
3 optional package missing.

Library use:

```python
from ragkit.pipeline import RAGPipeline
from ragkit.evaluation.benchmark import run_eval, compare, check_thresholds
from ragkit.evaluation.retrieval_metrics import recall_at_k, mrr
from ragkit.evaluation.answer_metrics import faithfulness, detect_hallucinations

p = RAGPipeline.mock(); p.ingest(["docs/"])
report = run_eval(p, dataset)                       # list of dicts from eval.jsonl
gate = check_thresholds(report, {"faithfulness": 0.85})
unsupported = detect_hallucinations(answer.answer, [h.chunk.text for h in answer.hits])
```

Prompt for a full evaluation plan: `evaluation.build-evaluation-suite`.

## Connections

- Where the gold chunk got lost, per retriever: `rag-retrieval-optimization` (`retrieval_debugger.py`).
- Chunking and embedding comparisons with Recall@K: `rag-chunking-engineering`, `rag-embedding-engineering`.
- Hallucination fixes in the prompt and citation format: `rag-prompt-engineering`.
- Verification inside an agent loop: `rag-agentic-workflows`.
- Production metrics, online evaluation and CI/CD: `rag-production-engineering`.
- Red-team datasets (injection, leakage): `rag-security-engineering`.

## Example prompts

- "Build an evaluation set for our policy assistant and give me a baseline."
- "Did switching to hybrid search actually help? Compare both configs."
- "Add a CI gate that fails if faithfulness drops below 0.85 or p95 goes over 3 s."
- "Which answers are hallucinating, and is it retrieval or generation?"
- "Run Ragas on our dataset and compare it with the offline metrics."
- "What does each query cost us, and where do the tokens go?"

## Further reading

- [references/metrics.md](references/metrics.md) - formulas, interpretation, heuristic vs judge scoring
- [references/datasets-and-gates.md](references/datasets-and-gates.md) - building datasets, synthetic questions, CI gate setup, significance
- [references/ragas-deepeval.md](references/ragas-deepeval.md) - adapter mapping, install, cost and caveats
