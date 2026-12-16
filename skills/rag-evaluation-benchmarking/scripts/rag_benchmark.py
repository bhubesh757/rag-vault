#!/usr/bin/env python3
"""Compare RAG configurations side by side on the same documents and questions (A/B or N-way benchmark).

Examples:
    python3 rag_benchmark.py --docs ../../../shared/sample_corpus --dataset ../../../shared/sample_corpus/eval.jsonl \
        --configs ../data/config_dense.json,../data/config_hybrid_rerank.json --mock
    python3 rag_benchmark.py --docs docs/ --dataset eval.jsonl --configs a.json,b.json,c.json --json --out cmp.json
    python3 rag_benchmark.py --docs docs/ --dataset eval.jsonl --configs base.json,new.json --fail-on-regression 0.02

Each config is a RAGConfig JSON (only the sections you change are needed).
Prints every metric per config, the best config per metric and the delta vs
the first (baseline). --fail-on-regression X exits 1 when any quality metric of
the last config drops more than X below the baseline.
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.evaluation import compare, load_dataset, run_eval

import _cli

LOWER = ("_ms", "latency", "cost", "tokens", "hallucination_rate", "idk_rate", "error_rate")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--configs", required=True, help="comma-separated RAGConfig files (first = baseline)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", help="write the comparison JSON")
    ap.add_argument("--fail-on-regression", type=float, metavar="DELTA")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    paths = [p.strip() for p in a.configs.split(",") if p.strip()]
    if not paths:
        raise ValueError("--configs is empty")
    for p in paths:
        if not Path(p).is_file():
            raise FileNotFoundError(f"config not found: {p}")
    rows = load_dataset(a.dataset)
    reports, names = [], []
    for p in paths:
        rag = _cli.build_pipeline(p, a.mock)
        rag.ingest(a.docs)
        name = Path(p).stem
        names.append(name)
        reports.append(run_eval(rag, rows, k=a.k, name=name))
    cmp = compare(reports, names)
    regressions = []
    if a.fail_on_regression is not None and len(reports) > 1:
        for row in cmp["metrics"]:
            d = row["delta_vs_first"].get(names[-1])
            if d is None or any(t in row["metric"] for t in LOWER):
                continue
            if d < -a.fail_on_regression:
                regressions.append(f"{row['metric']} {d:+.3f}")
    if a.out:
        Path(a.out).write_text(_cli.json.dumps(_cli.to_jsonable(cmp), indent=2), encoding="utf-8")
    if a.json:
        _cli.dump({**cmp, "regressions": regressions})
    else:
        w = max(10, *(len(n) for n in names))
        print(f"{'metric':<22}" + "".join(f"{n:>{w + 2}}" for n in names) + "   best")
        for row in cmp["metrics"]:
            vals = "".join(f"{(row['values'][n] if row['values'][n] is not None else float('nan')):>{w + 2}.4g}"
                           for n in names)
            print(f"{row['metric']:<22}{vals}   {cmp['best'].get(row['metric'], '')}")
        if regressions:
            print("\nregressions vs baseline: " + ", ".join(regressions))
    return 1 if regressions else 0


if __name__ == "__main__":
    _cli.run(main)
