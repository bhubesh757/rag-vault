"""Agentic RAG with LangGraph: planner, per-step retrieval strategy routing, reflection/verification, checkpointing.

    from agent import build_agent, build_pipeline
    agent = build_agent(build_pipeline(mock=True), checkpoint_path="agent.db", require_approval=True)
    agent.invoke({"question": "How long is the refund window?"}, thread_id="t1")   # pending_approval
    agent.invoke({"approved": True}, thread_id="t1")                               # approved

Graph:  plan -> route -> retrieve -> research -> rerank -> generate -> reflect
        reflect --(checks failed, retries left)--> research ; reflect --> human_review -> END

Nodes come from ragkit.agentic.AgentNodes; this module adds a ``route`` node that picks
a retrieval strategy per sub-question (keyword BM25, dense, hybrid, HyDE) and a
``retrieve`` node that runs it. Every step is mirrored to SQLite so a held run can be
approved from another process.
"""
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _ensure_ragkit() -> None:
    candidates = []
    if os.environ.get("RAG_VAULT_HOME"):
        candidates.append(Path(os.environ["RAG_VAULT_HOME"]).expanduser() / "shared")
    candidates += [p / "shared" for p in HERE.parents]
    for c in candidates:
        if (c / "ragkit" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return


_ensure_ragkit()

from ragkit._optional import has  # noqa: E402
from ragkit.agentic import AgentNodes, SQLiteCheckpointer  # noqa: E402
from ragkit.agentic.checkpoint import FallbackGraph  # noqa: E402
from ragkit.agentic.nodes import EDGES, END, AgentState, _merge  # noqa: E402
from ragkit.agentic.workflow import AgenticRAG  # noqa: E402
from ragkit.models import RAGConfig  # noqa: E402
from ragkit.pipeline import RAGPipeline  # noqa: E402
from ragkit.retrieval import BM25Index, DenseRetriever  # noqa: E402
from ragkit.retrieval.hybrid import reciprocal_rank_fusion  # noqa: E402
from ragkit.retrieval.query import hyde  # noqa: E402
from ragkit.security.acl import can_read, filter_for_user  # noqa: E402

STRATEGIES = ("keyword", "dense", "hybrid", "hyde")
_CODE = re.compile(r"\b[A-Z]{2,}-?\d{2,}\b|\"[^\"]+\"")


class State(AgentState, total=False):
    strategies: dict[str, str]


def choose_strategy(sub_question: str) -> str:
    """Exact identifiers -> keyword (BM25); very short/vague -> HyDE; otherwise hybrid."""
    if _CODE.search(sub_question):
        return "keyword"
    words = re.findall(r"\w+", sub_question)
    if len(words) <= 3:
        return "hyde"
    return "hybrid"


class StrategyNodes(AgentNodes):
    """AgentNodes plus a router that picks a retrieval strategy for every planned sub-question."""

    def __init__(self, pipeline: RAGPipeline, strategy_override: str | None = None, **kw: Any) -> None:
        super().__init__(pipeline, **kw)
        self.strategy_override = strategy_override
        self._bm25: dict[str, BM25Index] = {}

    def _bm25_for(self, namespace: str) -> BM25Index:
        if namespace not in self._bm25:
            self._bm25[namespace] = BM25Index(self.pipeline.store.chunks(namespace))
        return self._bm25[namespace]

    def route(self, state: dict[str, Any]) -> dict[str, Any]:
        plan = state.get("plan") or [state["question"]]
        strategies = {sub: self.strategy_override or choose_strategy(sub) for sub in plan}
        return {"strategies": strategies, "trace": self._trace(state, "route")}

    def _search(self, state: dict[str, Any], query: str, strategy: str) -> list:
        ns = state.get("namespace") or "default"
        n = max(self.k * 2, 10)
        groups, tenant = state.get("user_groups"), state.get("tenant")
        flt = filter_for_user(groups, tenant, base=state.get("filter")) if (groups is not None or tenant) \
            else state.get("filter")
        dense = DenseRetriever(self.pipeline.store, self.pipeline.embedder, ns)
        if strategy == "keyword":
            hits = self._bm25_for(ns).search(query, k=n, filter=flt)
        elif strategy == "dense":
            hits = dense.search(query, k=n, filter=flt)
        elif strategy == "hyde":
            hits = dense.search(hyde(query, llm=self.llm), k=n, filter=flt)
        else:
            hits = reciprocal_rank_fusion([dense.search(query, k=n, filter=flt),
                                           self._bm25_for(ns).search(query, k=n, filter=flt)])
        return [h for h in hits if can_read(h.chunk, groups, tenant)]  # defence in depth

    def retrieve(self, state: dict[str, Any]) -> dict[str, Any]:
        hits: list = []
        notes = list(state.get("notes") or [])
        for sub, strategy in (state.get("strategies") or {state["question"]: "hybrid"}).items():
            found = self._search(state, sub, strategy)
            notes.append(f"retrieve[{strategy}] {sub!r}: {len(found)} hits")
            hits = _merge(hits, found)
        return {"hits": [h.model_dump() for h in hits], "notes": notes, "trace": self._trace(state, "retrieve")}

    def node_map(self) -> dict[str, Any]:
        return {**super().node_map(), "route": self.route}


def build_pipeline(mock: bool = True, docs: str | Path = HERE / "sample_docs") -> RAGPipeline:
    cfg = RAGConfig.from_dict({
        "chunking": {"strategy": "recursive", "size": 200, "overlap": 0},
        "embedding": {"provider": "mock" if mock else os.environ.get("EMBEDDING_PROVIDER", "openai")},
        "store": {"backend": "memory"},
        "retrieval": {"mode": "hybrid", "k": 4, "rerank": "lexical"},
        "generation": {"provider": "mock" if mock else os.environ.get("LLM_PROVIDER", "openai")},
    })
    rag = RAGPipeline(cfg)
    rag.ingest([p for p in Path(docs).glob("*.md")])
    return rag


def build_agent(pipeline: RAGPipeline, checkpoint_path: str | None = None, require_approval: bool = False,
                k: int = 4, max_retries: int = 1, use_langgraph: bool | None = None,
                strategy: str | None = None) -> AgenticRAG | FallbackGraph:
    """Compile the graph with LangGraph when installed, else run the same nodes with FallbackGraph."""
    if strategy is not None and strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
    nodes = StrategyNodes(pipeline, strategy_override=strategy, k=k, max_retries=max_retries,
                          require_approval=require_approval)
    edges: dict[str, Any] = {**EDGES, "plan": "route", "route": "retrieve"}
    want = has("langgraph.graph") if use_langgraph is None else use_langgraph
    if want:
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import START, StateGraph

        g = StateGraph(State)
        for name, fn in nodes.node_map().items():
            g.add_node(name, fn)
        g.add_conditional_edges(START, nodes.entry, {"plan": "plan", "human_review": "human_review"})
        for src, dst in edges.items():
            g.add_edge(src, dst)
        g.add_conditional_edges("reflect", nodes.after_reflect,
                                {"research": "research", "human_review": "human_review"})
        return AgenticRAG(g.compile(checkpointer=MemorySaver()),
                          SQLiteCheckpointer(checkpoint_path) if checkpoint_path else None)
    edges["reflect"] = nodes.after_reflect
    return FallbackGraph(nodes.node_map(), edges, nodes.entry, SQLiteCheckpointer(checkpoint_path))


def mermaid() -> str:
    return """flowchart LR
    S([question]) --> P[plan: rewrite + decompose]
    P --> R{route: strategy per sub-question}
    R -->|ERR-4012, quoted terms| K[keyword BM25]
    R -->|normal question| H[hybrid dense + BM25 RRF]
    R -->|short or vague| Y[HyDE dense]
    K & H & Y --> RS[research: multi-query when coverage is low]
    RS --> RR[rerank] --> G[generate with citations]
    G --> V{reflect / verify}
    V -->|issues, retries left| RS
    V --> HR{human review}
    HR -->|approved or no approval needed| E([answer])
    HR -->|pending| CP[(SQLite checkpoint)]
    CP -. resume with approved=true .-> HR"""
