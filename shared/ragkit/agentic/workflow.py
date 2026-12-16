"""Agentic RAG: plan -> retrieve -> research -> rerank -> generate -> reflect/verify -> human review.

    g = build_agentic_rag(RAGPipeline.mock(), checkpoint_path="cp.db", require_approval=True)
    g.invoke({"question": "How long is the refund window?"}, thread_id="t1")   # status: pending_approval
    g.invoke({"approved": True}, thread_id="t1")                               # status: approved, answer set

Uses a LangGraph ``StateGraph`` when ``langgraph`` is installed, otherwise the
:class:`FallbackGraph` runner with the same nodes and routing. Both persist each
step to SQLite at ``checkpoint_path``, so a held run can be approved from another
process. The reflect node sends a failing draft back to research (``max_retries``).
"""
from __future__ import annotations

import uuid
from typing import Any

from .._optional import has
from ..llm.base import LLM
from ..log import get_logger
from .checkpoint import FallbackGraph, SQLiteCheckpointer
from .nodes import EDGES, END, AgentNodes, AgentState

log = get_logger("agentic")


class AgenticRAG:
    """A compiled LangGraph workflow with ``invoke(inputs, thread_id=...)`` and SQLite-mirrored state."""

    def __init__(self, compiled: Any, store: SQLiteCheckpointer | None) -> None:
        self.graph = compiled
        self.store = store

    def invoke(self, inputs: dict[str, Any], thread_id: str | None = None,
               config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run (or resume) a thread; returns the final state as a dict."""
        thread_id = thread_id or ((config or {}).get("configurable") or {}).get("thread_id") or uuid.uuid4().hex
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
        prior: dict[str, Any] = {}
        if self.store is not None:
            snap = self.graph.get_state(cfg)
            if not getattr(snap, "values", None):  # new process: restore the thread from the SQLite mirror
                prior = self.store.load(thread_id) or {}
        state = {**prior, **inputs}
        if "question" not in state and not prior:
            snap = self.graph.get_state(cfg)
            if not getattr(snap, "values", None):
                raise ValueError("input needs 'question' (or a thread_id with a saved run to resume)")
        out = dict(self.graph.invoke(state, cfg))
        out["thread_id"] = thread_id
        if self.store is not None:
            self.store.save(thread_id, "end", out)
        return out

    def get_state(self, thread_id: str) -> dict[str, Any] | None:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        values = dict(getattr(snap, "values", {}) or {})
        return values or (self.store.load(thread_id) if self.store else None)


def _build_langgraph(nodes: AgentNodes, checkpoint_path: str | None) -> AgenticRAG:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import START, StateGraph

    g = StateGraph(AgentState)
    for name, fn in nodes.node_map().items():
        g.add_node(name, fn)
    g.add_conditional_edges(START, nodes.entry, {"plan": "plan", "human_review": "human_review"})
    for src, dst in EDGES.items():
        g.add_edge(src, dst)
    g.add_conditional_edges("reflect", nodes.after_reflect, {"research": "research", "human_review": "human_review"})
    saver: Any = None
    if checkpoint_path and has("langgraph.checkpoint.sqlite"):
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver
        saver = SqliteSaver(sqlite3.connect(f"{checkpoint_path}.langgraph", check_same_thread=False))
    compiled = g.compile(checkpointer=saver or MemorySaver())
    return AgenticRAG(compiled, SQLiteCheckpointer(checkpoint_path) if checkpoint_path else None)


def build_agentic_rag(pipeline: Any, llm: LLM | None = None, checkpoint_path: str | None = None,
                      require_approval: bool = False, k: int = 5, max_retries: int = 1,
                      use_langgraph: bool | None = None) -> AgenticRAG | FallbackGraph:
    """Build the agentic workflow over ``pipeline`` (its retriever, filters and config).

    ``use_langgraph=None`` picks LangGraph when importable; ``False`` forces the fallback runner.
    """
    nodes = AgentNodes(pipeline, llm=llm, k=k, max_retries=max_retries, require_approval=require_approval)
    want = has("langgraph.graph") if use_langgraph is None else use_langgraph
    if want:
        try:
            return _build_langgraph(nodes, checkpoint_path)
        except ImportError as exc:
            log.warning("LangGraph unavailable (%s); using FallbackGraph", exc)
    edges: dict[str, Any] = {**EDGES, "reflect": nodes.after_reflect}
    return FallbackGraph(nodes.node_map(), edges, nodes.entry, SQLiteCheckpointer(checkpoint_path))


__all__ = ["build_agentic_rag", "AgenticRAG", "FallbackGraph", "SQLiteCheckpointer", "AgentNodes", "END"]
