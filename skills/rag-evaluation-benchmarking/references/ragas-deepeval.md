# Ragas and DeepEval adapters

ragkit's own metrics are offline heuristics. Ragas and DeepEval add LLM-judged
metrics. Both are optional: `ragkit.evaluation.benchmark` exposes
`ragas_eval(...)` and `deepeval_eval(...)`, which import the package lazily and
raise `MissingDependency` (CLI exit 3, with the `pip install` line) when it is
absent. Neither is needed for CI in mock mode.

## What the adapters do

1. Run the pipeline on each dataset case (or take answers you already have).
2. Convert each case to the framework's record: question, answer, retrieved
   contexts (chunk texts), ground truth.
3. Call the framework's evaluate function with the chosen metrics.
4. Return scores under the same metric names as the ragkit report where they
   overlap, so `compare` and `check_thresholds` work unchanged.

## Field mapping

| rag-vault | Ragas | DeepEval `LLMTestCase` |
|---|---|---|
| `question` | `user_input` (older: `question`) | `input` |
| `Answer.answer` | `response` (older: `answer`) | `actual_output` |
| chunk texts of `Answer.hits` | `retrieved_contexts` (older: `contexts`) | `retrieval_context` |
| `ground_truth` | `reference` (older: `ground_truth`) | `expected_output` |

Field names changed between Ragas versions; the adapter handles both spellings.

## Metric mapping

| ragkit metric | Ragas | DeepEval |
|---|---|---|
| faithfulness | `faithfulness` | `FaithfulnessMetric` |
| answer_relevancy | `answer_relevancy` (ResponseRelevancy) | `AnswerRelevancyMetric` |
| context_precision | `context_precision` | `ContextualPrecisionMetric` |
| context_recall | `context_recall` | `ContextualRecallMetric` |
| hallucinations | (use faithfulness) | `HallucinationMetric` (needs context, not retrieval_context) |
| - | `answer_correctness` | `GEval` with a correctness rubric |

## Install and run

```bash
pip install ragas        # or: pip install deepeval
export OPENAI_API_KEY=...   # the judge model's key, from the environment only
```

```python
from ragkit.evaluation.benchmark import ragas_eval, deepeval_eval
scores = ragas_eval(pipeline, dataset)       # dict metric -> mean score
scores = deepeval_eval(pipeline, dataset)
```

## Cost and reliability

- Each judged metric is one or more LLM calls per case: 200 cases x 4 metrics is
  roughly 800-2,000 judge calls. Run it nightly, not per commit.
- Use a strong, fixed judge model and temperature 0; record the judge model name
  in the report. Changing the judge changes the scores.
- Calibrate: label 50 answers by hand and check the judge agrees on at least 80%.
- Judges are biased towards long answers and their own model family. Compare
  configs with the same judge; do not compare absolute numbers across judges.
- Context sent to a hosted judge leaves your network: check data classification
  first (`rag-security-engineering`).
