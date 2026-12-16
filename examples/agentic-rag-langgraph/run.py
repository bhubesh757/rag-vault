#!/usr/bin/env python3
"""Agentic RAG demo (LangGraph): planning, strategy routing, reflection retries, checkpointed human approval.

    python3 examples/agentic-rag-langgraph/run.py --mock                  # all demo questions + approval flow
    python3 examples/agentic-rag-langgraph/run.py --mock --question "What does ERR-5031 mean?"
    python3 examples/agentic-rag-langgraph/run.py --mock --no-langgraph   # same nodes, built-in runner
    python3 examples/agentic-rag-langgraph/run.py --mermaid               # print the graph

Exit codes: 0 ok, 1 a demo check failed, 2 bad input.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

if "--mock" in sys.argv[1:]:  # mock mode never touches the network (no tiktoken download)
    os.environ.setdefault("RAGKIT_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agent import STRATEGIES, build_agent, build_pipeline, mermaid  # noqa: E402


def show(out: dict) -> None:
    print(f"  plan:       {out.get('plan')}")
    print(f"  strategies: {out.get('strategies')}")
    print(f"  trace:      {' -> '.join(out.get('trace') or [])}")
    if out.get("issues"):
        print(f"  issues:     {out['issues']}")
    print(f"  status:     {out.get('status')}")
    print(f"  answer:     {out.get('answer')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="mock embeddings + LLM (offline)")
    ap.add_argument("--question")
    ap.add_argument("--strategy", choices=STRATEGIES, help="force one retrieval strategy")
    ap.add_argument("--checkpoint", help="SQLite checkpoint file (default: a temp file)")
    ap.add_argument("--no-langgraph", action="store_true")
    ap.add_argument("--mermaid", action="store_true")
    a = ap.parse_args()
    if a.mermaid:
        print(mermaid())
        return 0
    try:
        rag = build_pipeline(mock=a.mock)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}\nhint: use --mock for offline mock models", file=sys.stderr)
        return 2
    tmp = tempfile.TemporaryDirectory()
    cp = a.checkpoint or str(Path(tmp.name) / "agent.db")
    use_lg = False if a.no_langgraph else None
    agent = build_agent(rag, checkpoint_path=cp, use_langgraph=use_lg, strategy=a.strategy)
    print(f"runner: {type(agent).__name__}  chunks: {rag.store.count()}  checkpoint: {cp}\n")

    if a.question:
        out = agent.invoke({"question": a.question}, thread_id="cli")
        print(f"Q: {a.question}")
        show(out)
        return 0

    failures = []
    for i, q in enumerate(json.loads((HERE / "sample_docs" / "questions.json").read_text())):
        out = agent.invoke({"question": q["question"]}, thread_id=f"demo-{i}")
        print(f"Q: {q['question']}")
        show(out)
        ok = q["expect"].lower() in (out.get("answer") or "").lower()
        if not a.strategy and q["strategy"] not in (out.get("strategies") or {}).values():
            ok = False
        print(f"  check:      {'ok' if ok else 'FAILED'}\n")
        if not ok:
            failures.append(q["question"])

    # human-in-the-loop: hold the answer, then approve it from a *new* agent instance (as another process would)
    print("Approval flow")
    held = build_agent(rag, checkpoint_path=cp, require_approval=True, use_langgraph=use_lg)
    first = held.invoke({"question": "How long is the refund window?"}, thread_id="approval")
    print(f"  first run:  status={first['status']} answer={first.get('answer')!r}")
    resumed = build_agent(rag, checkpoint_path=cp, require_approval=True, use_langgraph=use_lg)
    final = resumed.invoke({"approved": True}, thread_id="approval")
    print(f"  resumed:    status={final['status']} answer={final.get('answer')!r}")
    if first["status"] != "pending_approval" or final["status"] != "approved" or "30 days" not in (final.get("answer") or ""):
        failures.append("approval flow")
    print("\n" + ("all checks passed" if not failures else f"FAILED: {failures}"))
    tmp.cleanup()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
