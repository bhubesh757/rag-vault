#!/usr/bin/env python3
"""Run agentic RAG: plan sub-questions, retrieve, research more when coverage is low, rerank, answer, verify, optional human approval.

Examples:
    python3 agentic_rag.py --docs ../../../shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
    python3 agentic_rag.py --docs docs/ "Compare the Atlas Picker and Orion AMR prices and warranties" --mock --json
    python3 agentic_rag.py --docs docs/ "What is the restocking fee?" --mock --checkpoint cp.db --thread t1 --require-approval
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --approve          # publish the held answer
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --reject
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --history

Uses a LangGraph StateGraph when langgraph is installed (--no-langgraph forces
the built-in runner); both checkpoint every step to SQLite, so a held answer can
be approved later from another process. Exit 1 when the final answer failed
verification (--strict), 0 otherwise.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.agentic import SQLiteCheckpointer, build_agentic_rag

import _cli


def show(state: dict, as_json: bool) -> None:
    if as_json:
        keep = ("question", "status", "plan", "notes", "issues", "verified", "attempts", "answer", "citations",
                "draft", "trace", "usage")
        _cli.dump({k: state.get(k) for k in keep})
        return
    print(f"Q: {state.get('question')}")
    if state.get("plan"):
        print("plan:\n" + "\n".join(f"  - {p}" for p in state["plan"]))
    for n in state.get("notes") or []:
        print(f"note: {n}")
    print(f"trace: {' -> '.join(state.get('trace') or [])}")
    print(f"verified: {state.get('verified')} (attempts {state.get('attempts')})"
          + (f"; issues: {'; '.join(state['issues'])}" if state.get("issues") else ""))
    status = state.get("status")
    if status == "pending_approval":
        print(f"status: pending_approval -- draft held for review:\nDRAFT: {state.get('draft')}")
    else:
        print(f"status: {status}\nA: {state.get('answer')}")
    for c in state.get("citations") or state.get("draft_citations") or []:
        print(f"   [{c.get('chunk_id')}] {c.get('source')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--docs", help="documents to ingest")
    ap.add_argument("--config", help="RAGConfig JSON")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--checkpoint", help="SQLite checkpoint file (enables resume/approval)")
    ap.add_argument("--thread", help="thread id (default: new)")
    ap.add_argument("--require-approval", action="store_true", help="hold the answer for human approval")
    ap.add_argument("--approve", action="store_true", help="approve the answer held on --thread")
    ap.add_argument("--reject", action="store_true", help="reject the answer held on --thread")
    ap.add_argument("--history", action="store_true", help="print the checkpointed steps of --thread")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--no-langgraph", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 when verification fails")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    resuming = a.approve or a.reject or a.history
    if (a.approve or a.reject or a.history) and not (a.checkpoint and a.thread):
        ap.error("--approve/--reject/--history need --checkpoint and --thread")
    if a.approve and a.reject:
        ap.error("choose --approve or --reject")
    if a.history:
        rows = SQLiteCheckpointer(a.checkpoint).history(a.thread)
        if a.json:
            _cli.dump(rows)
        else:
            for r in rows:
                print(r if isinstance(r, str) else {k: r[k] for k in r if k != "state"})
        return 0
    if not resuming and not (a.question and a.docs):
        ap.error("give a question and --docs")
    rag = _cli.build_pipeline(a.config, a.mock)
    if a.docs:
        rag.ingest(a.docs)
    graph = build_agentic_rag(rag, llm=_cli.get_llm_for(a) if a.mock else None, checkpoint_path=a.checkpoint,
                              require_approval=a.require_approval or resuming, k=a.k, max_retries=a.max_retries,
                              use_langgraph=False if a.no_langgraph else None)
    if resuming:
        prior = graph.get_state(a.thread) or {}
        if prior.get("status") != "pending_approval":
            print(f"thread {a.thread}: nothing waiting for approval (status: {prior.get('status', 'unknown')})")
            if prior:
                show(prior, a.json)
            return 0
        state = graph.invoke({"approved": bool(a.approve)}, thread_id=a.thread)
    else:
        state = graph.invoke({"question": a.question}, thread_id=a.thread)
    show(state, a.json)
    if a.checkpoint and not a.json:
        print(f"(engine: {type(graph).__name__}; checkpoint {a.checkpoint}, thread {a.thread or 'auto'})")
    return 1 if a.strict and not state.get("verified") else 0


if __name__ == "__main__":
    _cli.run(main)
