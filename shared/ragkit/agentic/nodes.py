"""Node functions of the agentic RAG workflow (shared by the LangGraph and fallback runners).

Every node takes the state dict and returns a partial update. State values stay
JSON-serialisable (hits are stored as dicts) so any checkpointer can persist them.

    plan -> retrieve -> research -> rerank -> generate -> reflect --(issues, retries left)--> research
                                                                  \\-> human_review -> END
"""
from __future__ import annotations

from typing import Any, TypedDict

from ..evaluation.answer_metrics import detect_hallucinations
from ..generation import generate_answer
from ..llm.base import IDK, LLM
from ..models import SearchHit
from ..retrieval.query import decompose, multi_query, rewrite
from ..retrieval.rerank import LexicalReranker
from ..textutil import tokenize

END = "__end__"


class AgentState(TypedDict, total=False):
    """Workflow state. Inputs: question (+ optional filter, namespace, tenant, user_groups, approved)."""

    question: str
    filter: dict[str, Any] | None
    namespace: str
    tenant: str | None
    user_groups: list[str] | None
    plan: list[str]
    hits: list[dict[str, Any]]
    notes: list[str]
    draft: str
    draft_citations: list[dict[str, Any]]
    answer: str | None
    citations: list[dict[str, Any]]
    usage: dict[str, float]
    issues: list[str]
    attempts: int
    verified: bool
    approved: bool | None
    status: str
    trace: list[str]


def _hits(state: dict[str, Any]) -> list[SearchHit]:
    return [SearchHit.model_validate(h) for h in state.get("hits") or []]


def _merge(old: list[SearchHit], new: list[SearchHit]) -> list[SearchHit]:
    best: dict[str, SearchHit] = {h.chunk.id: h for h in old}
    for h in new:
        if h.chunk.id not in best or h.score > best[h.chunk.id].score:
            best[h.chunk.id] = h
    return sorted(best.values(), key=lambda h: -h.score)


def _coverage(question: str, hits: list[SearchHit]) -> float:
    q = set(tokenize(question))
    if not q:
        return 1.0
    seen = set(tokenize(" ".join(h.chunk.text for h in hits)))
    return len(q & seen) / len(q)


class AgentNodes:
    """The workflow's nodes, bound to a pipeline (retrieval, security filters) and an LLM."""

    def __init__(self, pipeline: Any, llm: LLM | None = None, k: int = 5, max_retries: int = 1,
                 require_approval: bool = False) -> None:
        self.pipeline = pipeline
        self.llm = llm or pipeline.llm
        self.k = k
        self.max_retries = max_retries
        self.require_approval = require_approval
        self.reranker = getattr(pipeline, "reranker", None) or LexicalReranker()

    def _trace(self, state: dict[str, Any], node: str) -> list[str]:
        return [*(state.get("trace") or []), node]

    def _retrieve(self, state: dict[str, Any], query: str) -> list[SearchHit]:
        return self.pipeline.retrieve(query, k=max(self.k * 2, 10), filter=state.get("filter"),
                                      namespace=state.get("namespace") or "default",
                                      user_groups=state.get("user_groups"), tenant=state.get("tenant"))

    # ------------------------------------------------------------ nodes
    def plan(self, state: dict[str, Any]) -> dict[str, Any]:
        """Rewrite the question and split it into sub-questions."""
        q = state["question"]
        steps = [rewrite(q, llm=self.llm), *decompose(q, llm=self.llm)]
        plan = list(dict.fromkeys(s for s in steps if s and s.strip()))
        # a new question never inherits an approval, answer or draft from an earlier run on the same thread
        return {"plan": plan, "attempts": 0, "issues": [], "notes": [], "verified": False, "status": "running",
                "approved": None, "answer": None, "citations": [], "draft": "", "draft_citations": [],
                "trace": ["plan"]}

    def retrieve(self, state: dict[str, Any]) -> dict[str, Any]:
        """Retrieve for every planned sub-question (security filters applied by the pipeline)."""
        hits: list[SearchHit] = []
        for sub in state.get("plan") or [state["question"]]:
            hits = _merge(hits, self._retrieve(state, sub))
        return {"hits": [h.model_dump() for h in hits], "trace": self._trace(state, "retrieve")}

    def research(self, state: dict[str, Any]) -> dict[str, Any]:
        """Widen the search (multi-query variants) when coverage is low or a previous answer failed checks."""
        hits = _hits(state)
        cov = _coverage(state["question"], hits)
        notes = list(state.get("notes") or [])
        if state.get("attempts", 0) > 0 or cov < 0.6 or len(hits) < self.k:
            for variant in multi_query(state["question"], n=3, llm=self.llm)[1:]:
                hits = _merge(hits, self._retrieve(state, variant))
            notes.append(f"research: coverage {cov:.2f} -> {_coverage(state['question'], hits):.2f}, "
                         f"{len(hits)} candidates")
        else:
            notes.append(f"research: coverage {cov:.2f}, no extra search needed")
        return {"hits": [h.model_dump() for h in hits], "notes": notes, "trace": self._trace(state, "research")}

    def rerank(self, state: dict[str, Any]) -> dict[str, Any]:
        """Rerank candidates against the original question and keep the top k."""
        top = self.reranker.rerank(state["question"], _hits(state), top_k=self.k)
        return {"hits": [h.model_dump() for h in top], "trace": self._trace(state, "rerank")}

    def generate(self, state: dict[str, Any]) -> dict[str, Any]:
        """Draft a cited answer from the top hits."""
        g = self.pipeline.config.generation
        ans = generate_answer(state["question"], _hits(state), self.llm, max_tokens=g.max_tokens,
                              system=g.system_prompt, prices=g.prices,
                              max_context_tokens=self.pipeline.config.retrieval.max_context_tokens)
        return {"draft": ans.answer, "draft_citations": [c.model_dump() for c in ans.citations],
                "usage": ans.usage, "trace": self._trace(state, "generate")}

    def reflect(self, state: dict[str, Any]) -> dict[str, Any]:
        """Verify the draft: grounded claims, valid citations, an actual answer."""
        draft = state.get("draft") or ""
        contexts = [h.chunk.text for h in _hits(state)]
        issues: list[str] = []
        if IDK in draft:
            issues.append("no answer found in the retrieved context")
        else:
            if not state.get("draft_citations"):
                issues.append("answer has no valid citations")
            issues += [f"unsupported claim: {c}" for c in detect_hallucinations(draft, contexts)]
        return {"issues": issues, "verified": not issues, "attempts": int(state.get("attempts", 0)) + 1,
                "trace": self._trace(state, "reflect")}

    def human_review(self, state: dict[str, Any]) -> dict[str, Any]:
        """Publish the draft, or hold it for approval when ``require_approval`` (resume with approved=True)."""
        trace = self._trace(state, "human_review")
        publish = {"answer": state.get("draft"), "citations": state.get("draft_citations") or [], "trace": trace}
        if not self.require_approval:
            return {**publish, "status": "done"}
        approved = state.get("approved")
        if approved is True:
            return {**publish, "status": "approved"}
        if approved is False:
            return {"answer": "", "citations": [], "status": "rejected", "trace": trace}
        return {"answer": None, "citations": [], "status": "pending_approval", "trace": trace}

    # ------------------------------------------------------------ routing
    def after_reflect(self, state: dict[str, Any]) -> str:
        """Retry research while checks fail and retries remain; then go to human review."""
        if not state.get("verified") and int(state.get("attempts", 0)) <= self.max_retries:
            return "research"
        return "human_review"

    @staticmethod
    def entry(state: dict[str, Any]) -> str:
        """Resume at human review when a held run receives a decision; otherwise start planning."""
        if state.get("status") == "pending_approval" and state.get("approved") is not None:
            return "human_review"
        return "plan"

    def node_map(self) -> dict[str, Any]:
        return {"plan": self.plan, "retrieve": self.retrieve, "research": self.research, "rerank": self.rerank,
                "generate": self.generate, "reflect": self.reflect, "human_review": self.human_review}


EDGES: dict[str, str] = {"plan": "retrieve", "retrieve": "research", "research": "rerank", "rerank": "generate",
                         "generate": "reflect", "human_review": END}
