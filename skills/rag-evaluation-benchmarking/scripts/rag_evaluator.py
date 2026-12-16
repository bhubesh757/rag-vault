#!/usr/bin/env python3
"""Evaluate a RAG pipeline on a question set: retrieval, faithfulness, relevancy, citations, hallucinations, latency and cost, with a regression gate.

Examples:
    python3 rag_evaluator.py --docs ../../../shared/sample_corpus --dataset ../../../shared/sample_corpus/eval.jsonl --mock
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --mock --thresholds ../data/thresholds.json --out report.json
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --config prod.json --judge openai --markdown report.md
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --mock --ragas      # needs ragas

Dataset (JSONL): {"question", "ground_truth", "gold_chunk_sources": [...]} and/or
"gold_chunk_ids". Thresholds (JSON): {"recall@5": 0.8, "faithfulness": 0.9,
"p95_ms": {"max": 2000}}; plain numbers are minimums except latency/cost/rate
keys, which are maximums. Exit 1 when the gate fails, so CI blocks the change.
Answer metrics are heuristic (token/claim overlap) unless --judge names an LLM.
"""
import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

from ragkit.evaluation import check_thresholds, load_dataset, ragas_eval, run_eval, to_markdown
from ragkit.llm import get_llm

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", help="RAGConfig JSON/YAML")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--name", default="run")
    ap.add_argument("--thresholds", help="JSON file with the regression gate")
    ap.add_argument("--out", help="write the full report (JSON)")
    ap.add_argument("--markdown", help="write a Markdown summary")
    ap.add_argument("--judge", help="LLM provider for LLM-as-judge answer metrics (openai, anthropic, azure)")
    ap.add_argument("--ragas", action="store_true", help="also run RAGAS (optional package)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = ap.parse_args()
    rows = load_dataset(a.dataset)
    if not rows:
        raise ValueError(f"{a.dataset}: empty dataset")
    thresholds = _cli.read_json(a.thresholds) if a.thresholds else None
    if thresholds is not None and not isinstance(thresholds, dict):
        raise ValueError("--thresholds must hold a JSON object")
    rag = _cli.build_pipeline(a.config, a.mock)
    rep = rag.ingest(a.docs)
    judge = get_llm(a.judge) if a.judge and not a.mock else None
    report = run_eval(rag, rows, k=a.k, name=a.name, judge=judge)
    gate = check_thresholds(report, thresholds) if thresholds else None
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if a.markdown:
        Path(a.markdown).write_text(to_markdown(report), encoding="utf-8")
    extra = None
    if a.ragas:
        extra = ragas_eval(rag, rows)
    summary = {"name": report.name, "questions": report.n, "documents": rep.documents, "chunks": rep.chunks,
               "metrics": report.metrics, "latency": report.latency, "cost": report.cost,
               "gate": gate.model_dump() if gate is not None else None, "ragas": str(extra) if extra is not None else None}
    if a.json:
        _cli.dump(summary)
    else:
        print(f"evaluated {report.n} questions on {rep.documents} documents ({rep.chunks} chunks), k={a.k}")
        for key, val in report.metrics.items():
            print(f"  {key:<22} {val:.3f}")
        print(f"  {'latency p50/p95 ms':<22} {report.latency.get('p50_ms', 0):.1f} / {report.latency.get('p95_ms', 0):.1f}")
        print(f"  {'cost per query usd':<22} {report.cost.get('cost_per_query_usd', 0):.6f}")
        flagged = [c for c in report.cases if c.error or c.hallucinations or c.metrics.get("hit_rate@%d" % a.k) == 0]
        for c in flagged[:10]:
            why = c.error or ("unsupported claims: " + "; ".join(c.hallucinations)[:120] if c.hallucinations
                              else "gold source not retrieved")
            print(f"  ! {c.question[:70]}: {why}")
        if extra is not None:
            print(f"ragas: {extra}")
        if gate is not None:
            print(f"\ngate: {'PASS' if gate.passed else 'FAIL'}")
            for key, chk in gate.checked.items():
                bound = f">= {chk['min']}" if "min" in chk else f"<= {chk['max']}"
                print(f"  {'ok ' if chk['passed'] else 'BAD'} {key:<22} {chk['value']} ({bound})")
        if a.out:
            print(f"wrote {a.out}")
    if gate is not None and not gate.passed:
        print("regression gate failed: " + "; ".join(gate.failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    _cli.run(main)
