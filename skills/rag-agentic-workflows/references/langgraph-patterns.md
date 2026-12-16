# LangGraph patterns for agentic RAG

LangGraph is optional in rag-vault; `ragkit.agentic.workflow` falls back to a
sequential `FallbackGraph` with the same node functions. The patterns below are
for the LangGraph path. Check the LangGraph documentation for the exact API of
your installed version; names have changed between releases.

## State

```python
from typing import TypedDict

class RAGState(TypedDict, total=False):
    question: str
    plan: list[str]
    hits: list            # SearchHit
    notes: list[str]
    draft: str
    citations: list       # Citation
    unsupported: list[str]
    steps: int
    approved: bool
    answer: str
```

Keep state small and serialisable: it is written to the checkpointer after every node.

## Graph wiring

```python
from langgraph.graph import StateGraph, END

g = StateGraph(RAGState)
for name, fn in [("plan", plan), ("retrieve", retrieve), ("research", research),
                 ("rerank", rerank), ("generate", generate), ("verify", verify),
                 ("human_review", human_review)]:
    g.add_node(name, fn)
g.set_entry_point("plan")
g.add_edge("plan", "retrieve")
g.add_edge("retrieve", "research")
g.add_edge("research", "rerank")
g.add_edge("rerank", "generate")
g.add_edge("generate", "verify")

def after_verify(state: RAGState) -> str:
    if state.get("unsupported") and state.get("steps", 0) < MAX_STEPS:
        return "retrieve"
    if REQUIRE_APPROVAL:
        return "human_review"
    return END

g.add_conditional_edges("verify", after_verify)
g.add_edge("human_review", END)
app = g.compile(checkpointer=checkpointer, interrupt_before=["human_review"] if REQUIRE_APPROVAL else None)
```

Every conditional edge that can loop must read a counter and have an exit.

## Checkpointing and resume

- Use a persistent checkpointer (SQLite for single-node, Postgres for services).
- Pass a `thread_id` per conversation or job: `app.invoke(inputs, config={"configurable": {"thread_id": "t1"}})`.
- After an interrupt (human review), resume with the same thread id once the
  approval is recorded in state.

## Node rules

- Each node does one thing and returns only the keys it changes.
- Retrieval nodes take filters from the authenticated request, never from the LLM.
- Tool nodes validate arguments against a schema and check permissions in code.
- Increment `steps` in every node that can be revisited.

## Testing agents

- Run with `MockLLM` and the memory store: deterministic, offline.
- Unit-test each node function directly with a hand-built state.
- Graph tests: the verify loop exits after MAX_STEPS; human_review interrupts when
  required; resuming from a checkpoint yields the same final answer.
- Evaluate on a labelled set: success rate, faithfulness, average steps, tokens,
  p95 latency; compare against the fixed pipeline.
