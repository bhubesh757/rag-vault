#!/usr/bin/env python3
"""Transform a user query: conversational rewrite, multi-query expansion, decomposition or HyDE.

Examples:
    python3 query_rewriter.py "what about opened ones?" --history ../data/history.json --mode rewrite --mock
    python3 query_rewriter.py "Orion AMR price and warranty" --mode decompose
    python3 query_rewriter.py "refund window" --mode multi --n 4 --json
    python3 query_rewriter.py "How do I reset an Orion AMR?" --mode hyde --llm openai

Without an LLM (or with --mock) deterministic heuristics are used, so it runs offline.
History file: JSON list of {"role": "user"|"assistant", "content": "..."} (or plain strings).
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.retrieval import decompose, hyde, multi_query, rewrite

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--history", help="JSON file with the conversation so far")
    ap.add_argument("--mode", choices=["rewrite", "multi", "decompose", "hyde"], default="rewrite")
    ap.add_argument("--n", type=int, default=3, help="number of queries for --mode multi")
    ap.add_argument("--llm", default="mock", help="mock, openai, azure, anthropic")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not a.query.strip():
        raise ValueError("empty query")
    history = None
    if a.history:
        history = _cli.read_json(a.history)
        if isinstance(history, dict):
            history = history.get("history") or history.get("messages") or []
        if not isinstance(history, list):
            raise ValueError("--history must be a JSON list of turns")
    llm = _cli.get_llm_for(a)
    standalone = rewrite(a.query, history=history, llm=llm) if history else a.query
    if a.mode == "rewrite":
        out = [rewrite(a.query, history=history, llm=llm)]
    elif a.mode == "multi":
        out = multi_query(standalone, n=a.n, llm=llm)
    elif a.mode == "decompose":
        out = decompose(standalone, llm=llm)
    else:
        out = [hyde(standalone, llm=llm)]
    if a.json:
        _cli.dump({"query": a.query, "mode": a.mode, "standalone": standalone, "output": out,
                   "llm": getattr(llm, "name", "mock")})
    else:
        print(f"input:      {a.query}")
        if history:
            print(f"standalone: {standalone}")
        print(f"{a.mode}:")
        for q in out:
            print(f"  - {q}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
