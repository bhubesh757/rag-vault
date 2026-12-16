#!/usr/bin/env python3
"""Graph RAG demo: build a knowledge graph from three documents and answer multi-hop questions, compared with vector-only RAG.

    python3 examples/graph-rag/run.py --mock                    # all demo questions, exit 1 if a graph answer is wrong
    python3 examples/graph-rag/run.py --mock --question "Who is the CEO of Helix Sensors?"
    python3 examples/graph-rag/run.py --mock --mermaid          # print the knowledge graph as Mermaid
    python3 examples/graph-rag/run.py --mock --save kg.json     # save the graph

Exit codes: 0 ok, 1 a demo check failed, 2 bad input.
"""
import argparse
import json
import os
import sys
from pathlib import Path

if "--mock" in sys.argv[1:]:  # mock mode never touches the network (no tiktoken download)
    os.environ.setdefault("RAGKIT_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from graph_rag import GraphRAG  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="mock embeddings + LLM, heuristic extraction (offline)")
    ap.add_argument("--docs", default=str(HERE / "sample_docs"))
    ap.add_argument("--question")
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--mermaid", action="store_true")
    ap.add_argument("--save")
    a = ap.parse_args()
    if not Path(a.docs).exists():
        print(f"error: {a.docs} not found", file=sys.stderr)
        return 2
    try:
        g = GraphRAG.build(a.docs, mock=a.mock, hops=a.hops)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}\nhint: use --mock for offline mock models", file=sys.stderr)
        return 2
    s = g.kg.stats()
    print(f"knowledge graph: {s['nodes']} entities, {s['edges']} relations {s['relations']}")
    if a.save:
        g.save(a.save)
        print(f"saved graph to {a.save}")
    if a.mermaid:
        print(g.kg.to_mermaid())
        return 0
    if a.question:
        ans = g.ask(a.question)
        print(f"\nQ: {a.question}\n  path:   {g.path(a.question)}\n  answer: {ans.answer}")
        return 0

    failures, base_ok = [], 0
    questions = json.loads((HERE / "sample_docs" / "questions.json").read_text())
    for q in questions:
        ans, base = g.ask(q["question"]), g.baseline(q["question"])
        ok = q["expect"].lower() in ans.answer.lower()
        b_ok = q["expect"].lower() in base.answer.lower()
        base_ok += b_ok
        print(f"\nQ: {q['question']}  ({q['hops']} hop{'s' if q['hops'] > 1 else ''})")
        print(f"  path:        {' ; '.join(g.path(q['question'])) or '(none)'}")
        print(f"  graph RAG:   [{'ok' if ok else 'WRONG'}] {ans.answer}")
        print(f"  vector only: [{'ok' if b_ok else 'miss'}] {base.answer}")
        if not ok:
            failures.append(q["question"])
    n = len(questions)
    print(f"\ngraph RAG {n - len(failures)}/{n} correct, vector-only {base_ok}/{n}")
    print("all checks passed" if not failures else f"FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
