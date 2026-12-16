# Agentic RAG with LangGraph

A LangGraph `StateGraph` that plans, routes each sub-question to the retrieval strategy that suits it,
widens the search when coverage is low, verifies its own draft, retries when verification fails,
and can hold an answer for human approval. Every step is checkpointed to SQLite, so a held run can be
approved later from a different process.

```mermaid
flowchart LR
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
    CP -. resume with approved=true .-> HR
```

| Node | What it does |
|---|---|
| plan | rewrites the question and splits compound questions ("X and who Y?") into sub-questions |
| route | picks `keyword` for exact identifiers, `hyde` for very short questions, `hybrid` otherwise (`--strategy` forces one) |
| retrieve | runs each sub-question with its strategy; ACL/tenant filters applied, then re-checked per hit |
| research | adds multi-query variants when question-term coverage is below 0.6, or on a retry |
| rerank / generate | lexical rerank, then a cited answer |
| reflect | verifies: an actual answer, valid citations, no unsupported claims; sends failures back to research (`max_retries`) |
| human_review | publishes, or holds the draft (`pending_approval`) until `{"approved": true}` arrives on the same thread |

## Run

```bash
python3 examples/agentic-rag-langgraph/run.py --mock                 # 5 questions + approval flow, exit 1 on failure
python3 examples/agentic-rag-langgraph/run.py --mock --question "What does ERR-5031 mean?"
python3 examples/agentic-rag-langgraph/run.py --mock --no-langgraph  # same nodes without LangGraph
python3 -m unittest discover -s examples/agentic-rag-langgraph/tests
```

Without `langgraph` installed the example runs the same nodes and routing with ragkit's `FallbackGraph`.
The graph nodes come from `ragkit.agentic.AgentNodes`; `agent.py` adds the `route` node and a strategy-aware
`retrieve`, which is the pattern to copy when you need your own nodes.

## Production notes
- Use a real LLM for planning and verification (`EMBEDDING_PROVIDER` / `LLM_PROVIDER` in `.env`); the mock
  planner only splits on "and" / "vs".
- Cap cost: `max_retries` bounds the reflect loop; log `trace` and `notes` for every run.
- Use LangGraph's `SqliteSaver`/`PostgresSaver` for durable checkpoints in multi-replica deployments.
- Approval decisions should come from an authenticated reviewer, never from the model or the document text.
