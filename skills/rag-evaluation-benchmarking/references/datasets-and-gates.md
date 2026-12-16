# Evaluation datasets and regression gates

## Building the dataset

| Source | Good for | Watch out for |
|---|---|---|
| Real user queries (logs, tickets, search logs) | Realistic phrasing and topic mix | Anonymise first: remove names, emails, ids (`ragkit.security.pii.redact`) |
| Subject-matter experts | Correct ground truths, hard cases | Slow; ask for 20-50 high-value cases each |
| Synthetic questions from chunks (LLM) | Coverage of the whole corpus, quick start | Too easy (copies chunk wording); review a sample; mark as synthetic |
| Past failures and bug reports | Regression protection | Keep every fixed failure as a permanent case |
| Adversarial cases | Injection, leakage, out-of-scope | Keep in a separate security set (`rag-security-engineering`) |

### Coverage checklist

Stratify and tag each case with `type`:

- `fact` - single fact in one chunk
- `multi_part` - two or more facts, possibly in different chunks
- `exact_term` - error codes, SKUs, ids, names, acronyms
- `comparison` - "how does A differ from B"
- `multi_hop` - needs a relation between entities across documents
- `temporal` - "latest", "as of 2025", versioned policies
- `unanswerable` - answer not in the corpus (`answerable: false`)
- `follow_up` - needs chat history (add `history` to the case)

Aim for at least 10 cases per type that matters to the product, 200+ cases total
before gating a release, and 10-20% unanswerable.

### Labelling rules

1. Ground truth is a short, complete answer in plain words, not a copy of the chunk.
2. Gold sources are the minimum set of documents needed to answer.
3. One question per case; split compound questions unless testing `multi_part`.
4. Record the corpus version (`dataset_version`, `corpus_snapshot`) with the dataset.
5. Two people label 10% of cases independently; disagreements go to the owner.

### Synthetic generation (quick start)

1. Sample chunks across documents (stratified by source and section).
2. Ask an LLM: "Write one question a user would ask that this passage answers,
   using different words than the passage. Then the answer." Return JSON.
3. Drop questions that copy 5+ consecutive words from the chunk.
4. Human-review at least 20% and every case that fails in the first run.

### Versioning

- Keep `eval/dataset.jsonl` in the repository next to the code it tests.
- Changing a case is a reviewed change; never edit cases to make a run pass.
- When documents change, re-check the gold sources of affected cases
  (the ingestion manifest lists changed sources).

## The gate

### Thresholds file

Minimums for quality metrics, maximums for latency, tokens and cost. Key names are
the metric names in the evaluator report. Start from `data/` in this skill.

Pick values like this:

1. Run the baseline three times; take the lowest score of each metric.
2. Set the threshold 2-3 points below that (quality) or 15-20% above (latency, cost).
3. Raise thresholds when a change lifts the baseline for two weeks; never lower
   them in the change that causes the drop.

### Two gates, two speeds

| Gate | When | Mode | Dataset | Purpose |
|---|---|---|---|---|
| PR gate | Every pull request | `--mock` | 50-100 cases | Catches broken plumbing: chunking, filters, citations, prompt format |
| Release gate | Nightly and before release | Real embedder and LLM | Full set | Catches quality regressions; LLM-judge metrics |

### CI example (GitHub Actions)

```yaml
name: rag-eval
on: [pull_request]
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.11"}
      - run: pip install -r requirements.txt
      - name: Offline evaluation gate
        run: |
          python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py \
            --docs docs/ --dataset eval/dataset.jsonl --mock \
            --thresholds eval/thresholds.json --out eval-report.json
      - uses: actions/upload-artifact@v4
        if: always()
        with: {name: eval-report, path: eval-report.json}
```

The release job is the same with the `--mock` flag removed and provider keys from
the CI secret store (never in the repository).

### Comparing configurations

`rag_benchmark.py --configs a.json,b.json` runs each `RAGConfig` on the same
dataset and prints one column per config. Change one thing per config so the
difference is attributable. Typical sweeps:

| Sweep | Values |
|---|---|
| Chunk size | 300, 500, 800 tokens with 10% overlap |
| Retrieval mode | dense, bm25, hybrid RRF |
| Candidates and final k | 20/5, 50/5, 50/8 |
| Reranker | none, lexical, cross-encoder |
| Context budget | 1000, 2000, 3000 tokens |
| Model | small vs large generation model |

## Online evaluation (after release)

- Log question, retrieved ids, answer, citations, latency and tokens (no raw PII).
- Collect thumbs up/down and "source was wrong" feedback; review weekly.
- Sample 1-2% of traffic for LLM-judge faithfulness; alert on a drop.
- Feed failures back into the dataset.
