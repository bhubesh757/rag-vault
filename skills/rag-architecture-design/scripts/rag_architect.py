#!/usr/bin/env python3
"""Recommend a RAG architecture from requirements, draw Mermaid diagrams for ten patterns and estimate monthly cost.

Examples:
    python3 rag_architect.py recommend --requirements ../data/requirements_enterprise.json
    python3 rag_architect.py recommend --requirements req.json --json
    python3 rag_architect.py diagram --pattern hybrid
    python3 rag_architect.py diagram --pattern multi-tenant --out diagram.md
    python3 rag_architect.py patterns
    python3 rag_architect.py estimate --docs 10000 --avg-pages 12 --queries-per-day 50000
    python3 rag_architect.py estimate --docs 2000 --avg-pages 30 --queries-per-day 1000 --llm-in 0.003 --llm-out 0.015

Patterns: basic, advanced, hybrid, agentic, graph, multimodal, hierarchical,
enterprise, streaming, multi-tenant. Requirements JSON keys (all optional):
documents, avg_pages, formats, queries_per_day, latency_p95_ms, multi_tenant,
tenants, acl, multi_hop, relationships, multi_step, tools, images, tables,
freshness ("realtime"|"hourly"|"daily"|"weekly"), streaming_answers,
self_hosted, existing_postgres, cloud, compliance (list), budget_usd_month,
hierarchical (long structured documents), exact_terms (codes, SKUs, names).
Prices are illustrative defaults in USD; pass your provider's current prices.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import math
from pathlib import Path

import _cli

PATTERNS = {
    "basic": {
        "summary": "Load, chunk, embed, top-k vector search, prompt with citations. Start here.",
        "when": "Small corpus, simple factual questions, prototype or internal tool.",
        "components": ["loader", "recursive chunker", "embedding model", "vector store", "LLM with citation prompt"],
        "mermaid": """flowchart LR
    subgraph Ingest
        D[Documents] --> L[Loader + cleaner] --> C[Recursive chunker] --> E[Embedding model] --> V[(Vector store)]
    end
    subgraph Query
        Q[User question] --> QE[Embed query] --> S[Top-k vector search]
        V --> S
        S --> P[Prompt: context + question] --> G[LLM] --> A[Answer with citations]
    end""",
    },
    "advanced": {
        "summary": "Query rewriting, hybrid candidates, reranking, context compression and answer checks.",
        "when": "Basic RAG misses answers or hallucinates; questions are conversational or vague.",
        "components": ["query rewriter / multi-query", "hybrid retrieval", "cross-encoder reranker",
                       "context compression", "grounding / citation check"],
        "mermaid": """flowchart LR
    Q[Question + chat history] --> RW[Query rewrite / multi-query / HyDE]
    RW --> R1[Dense search]
    RW --> R2[BM25 search]
    R1 --> F[RRF fusion]
    R2 --> F
    F --> RR[Cross-encoder rerank, top 50 to 5]
    RR --> CC[Context compression + dedupe + token budget]
    CC --> G[LLM with citation prompt]
    G --> CHK{Grounded and cited?}
    CHK -- yes --> A[Answer]
    CHK -- no --> IDK[Refuse or retry with more context]""",
    },
    "hybrid": {
        "summary": "Dense + BM25 in parallel with the same metadata filter, fused with RRF, then reranked.",
        "when": "Queries mix semantics with exact terms: product codes, error codes, names, SKUs.",
        "components": ["BM25 / sparse index", "dense index", "metadata filter", "RRF or weighted fusion", "reranker"],
        "mermaid": """flowchart LR
    Q[Query] --> FLT[Build filter: tenant, ACL, metadata]
    FLT --> DS[Dense vector search k=50]
    FLT --> SP[BM25 keyword search k=50]
    DS --> RRF[Reciprocal rank fusion]
    SP --> RRF
    RRF --> RR[Reranker]
    RR --> CTX[Context builder]
    CTX --> LLM[LLM] --> A[Answer + citations]""",
    },
    "agentic": {
        "summary": "A planner chooses tools and retrieval strategies, reflects on evidence and verifies the answer.",
        "when": "Multi-step questions, several sources or tools, research tasks, need for self-correction.",
        "components": ["planner", "router over retrievers/tools", "reflection loop", "verifier",
                       "checkpointing (resume)", "optional human approval"],
        "mermaid": """flowchart TD
    Q[Question] --> PL[Plan sub-questions]
    PL --> RT{Route each step}
    RT -->|docs| VR[Vector / hybrid retrieval]
    RT -->|entities| GR[Graph retrieval]
    RT -->|live data| TL[Tool / API call]
    VR --> EV[Collect evidence]
    GR --> EV
    TL --> EV
    EV --> GEN[Draft answer]
    GEN --> REF{Reflect: evidence sufficient?}
    REF -- no, max 2 loops --> PL
    REF -- yes --> VER[Verify claims against evidence]
    VER --> HR{Needs approval?}
    HR -- yes --> HUM[Human review] --> A[Final answer]
    HR -- no --> A
    CP[(Checkpoint store)] -.-> PL""",
    },
    "graph": {
        "summary": "Entities and relations extracted into a knowledge graph; traversal plus vector search for multi-hop.",
        "when": "Questions follow relationships: who reports to whom, what depends on what, ownership chains.",
        "components": ["entity + relation extraction", "entity resolution", "graph store (Neo4j or in-memory)",
                       "graph traversal retriever", "vector retriever", "hybrid merge"],
        "mermaid": """flowchart LR
    subgraph Build
        D[Documents] --> X[Entity + relation extraction] --> ER[Entity resolution] --> KG[(Knowledge graph)]
        D --> CH[Chunks] --> VS[(Vector store)]
    end
    subgraph Answer
        Q[Question] --> EL[Link entities in question]
        EL --> TR[Traverse 1-2 hops] --> SUB[Subgraph facts]
        Q --> VQ[Vector search] --> TXT[Supporting chunks]
        KG --> TR
        VS --> VQ
        SUB --> M[Merge facts + chunks]
        TXT --> M
        M --> LLM[LLM multi-hop answer] --> A[Answer + path + citations]
    end""",
    },
    "multimodal": {
        "summary": "Text, tables and images are parsed separately, captioned or embedded, and retrieved together.",
        "when": "PDFs with charts, scanned pages, product photos, slides, diagrams.",
        "components": ["layout-aware parser", "OCR", "table extractor", "image captioner / multimodal embedder",
                       "per-modality indexes", "multimodal LLM"],
        "mermaid": """flowchart LR
    D[PDF / slides / images] --> LP[Layout parser]
    LP --> TX[Text blocks] --> TE[Text embeddings]
    LP --> TB[Tables] --> TS[Table to markdown + summary] --> TE
    LP --> IM[Images / figures] --> CAP[Caption + OCR] --> TE
    IM --> IE[Image embeddings]
    TE --> V1[(Text index)]
    IE --> V2[(Image index)]
    Q[Question] --> R[Retrieve from both indexes]
    V1 --> R
    V2 --> R
    R --> MM[Multimodal LLM] --> A[Answer citing page + figure]""",
    },
    "hierarchical": {
        "summary": "Summaries at document and section level route the search; small chunks give precision, parents give context.",
        "when": "Long structured documents (manuals, contracts, filings) where the right section matters.",
        "components": ["document summaries index", "section index", "parent-child chunks",
                       "two-stage retrieval", "parent expansion"],
        "mermaid": """flowchart TD
    Q[Question] --> S1[Search document summaries]
    S1 --> TOP[Top documents]
    TOP --> S2[Search sections inside them]
    S2 --> S3[Search child chunks inside sections]
    S3 --> EXP[Expand to parent chunks]
    EXP --> CTX[Context in reading order]
    CTX --> LLM[LLM] --> A[Answer with section citations]
    subgraph Index
        DOC[(Doc summaries)]
        SEC[(Section summaries)]
        CHD[(Child chunks with parent_id)]
    end
    DOC -.-> S1
    SEC -.-> S2
    CHD -.-> S3""",
    },
    "enterprise": {
        "summary": "Many sources, incremental sync, ACLs, PII handling, audit, caching, evaluation gates and observability.",
        "when": "Company-wide assistant over SharePoint/Confluence/Drive/tickets with permissions and compliance.",
        "components": ["connectors + incremental sync", "security scan + PII redaction", "ACL metadata",
                       "hybrid retrieval + reranker", "response cache", "audit log", "eval gate in CI",
                       "metrics + tracing"],
        "mermaid": """flowchart LR
    subgraph Sources
        SP[SharePoint] --- CF[Confluence] --- GD[Drive] --- TK[Tickets]
    end
    Sources --> SYNC[Incremental sync + manifest]
    SYNC --> SEC[Injection / PII / secrets scan]
    SEC --> ING[Parse, chunk, attach ACL + tenant]
    ING --> EMB[Embed with cache]
    EMB --> VS[(Vector store)]
    ING --> BM[(BM25 index)]
    U[User via SSO] --> GW[API gateway: auth, rate limit]
    GW --> CACHE{Response cache}
    CACHE -- miss --> RET[Hybrid retrieval with ACL filter]
    VS --> RET
    BM --> RET
    RET --> RR[Rerank] --> LLM[LLM] --> GUARD[Grounding + output guard]
    GUARD --> GW
    GW --> AUD[(Audit log)]
    LLM --> OBS[Metrics, traces, cost]
    EVAL[Eval suite in CI] -. gate .-> ING""",
    },
    "streaming": {
        "summary": "Change events update the index within seconds; answers stream token by token over SSE.",
        "when": "Fresh data (tickets, chat, prices, incidents) and chat UIs that need fast first tokens.",
        "components": ["change data capture / webhooks", "queue (Kafka, SQS, Redis)", "ingest workers",
                       "upsert + delete by source", "SSE / WebSocket streaming", "freshness monitor"],
        "mermaid": """flowchart LR
    SRC[Source systems] -->|CDC / webhooks| Q[(Queue)]
    Q --> W1[Ingest worker]
    Q --> W2[Ingest worker]
    W1 --> UPS[Delete old chunks by source + upsert new]
    W2 --> UPS
    UPS --> VS[(Vector store)]
    U[Client] -->|POST /query/stream| API[API]
    API --> RET[Retrieve] --> LLM[LLM stream]
    VS --> RET
    LLM -->|SSE tokens| U
    UPS --> FM[Freshness lag metric]""",
    },
    "multi-tenant": {
        "summary": "Tenant identity from the API key is forced into every filter or namespace; no cross-tenant reads.",
        "when": "SaaS product serving many customers from shared infrastructure.",
        "components": ["API key -> tenant + groups", "namespace or filter per tenant", "per-tenant quotas",
                       "per-tenant cache keys", "isolation tests in CI", "per-tenant usage metering"],
        "mermaid": """flowchart LR
    A1[Tenant A user] --> GW[API gateway]
    B1[Tenant B user] --> GW
    GW --> AUTH[Resolve API key to tenant + groups]
    AUTH --> FLT[Force tenant + ACL into filter]
    FLT --> RET[Retriever]
    RET --> NSA[(Namespace: tenant A)]
    RET --> NSB[(Namespace: tenant B)]
    RET --> POST[Post-filter: can_read check]
    POST --> LLM[LLM] --> RESP[Answer]
    GW --> QUOTA[Per-tenant quota + metering]
    TEST[Isolation test in CI] -.-> RET""",
    },
}

STORES = {
    "memory": "In-memory (prototype, tests, < 100k chunks on one box)",
    "faiss": "FAISS (embedded, fast, no server; you manage persistence and filtering)",
    "chroma": "Chroma (embedded or server, simple metadata filters)",
    "qdrant": "Qdrant (server or cloud, strong payload filtering, multi-tenancy, hybrid)",
    "pgvector": "pgvector (Postgres you already run; SQL filters, transactions)",
    "pinecone": "Pinecone (managed serverless, namespaces)",
    "weaviate": "Weaviate (server or cloud, built-in hybrid BM25 + vector)",
}

DEFAULT_PRICES = {
    "embed_per_1k": 0.00002,      # text-embedding-3-small class model, USD per 1k tokens
    "llm_in_per_1k": 0.0025,      # mid-size chat model input, USD per 1k tokens
    "llm_out_per_1k": 0.01,       # output
    "rerank_per_1k_queries": 1.0,  # hosted reranker, USD per 1k queries
    "vector_gb_month": 0.33,      # managed vector DB storage per GB-month (serverless class)
    "vector_base_month": 70.0,    # smallest managed cluster / minimum spend
}


def estimate(docs: int, avg_pages: float, queries_per_day: float, tokens_per_page: int = 500,
             chunk_tokens: int = 400, overlap: float = 0.1, dim: int = 1536, context_tokens: int = 3000,
             answer_tokens: int = 300, cache_hit_rate: float = 0.2, rerank: bool = True,
             reembed_per_month: float = 0.1, prices: dict | None = None) -> dict:
    """Back-of-the-envelope monthly cost and size for a RAG system."""
    p = {**DEFAULT_PRICES, **(prices or {})}
    corpus_tokens = docs * avg_pages * tokens_per_page
    chunks = math.ceil(corpus_tokens * (1 + overlap) / chunk_tokens) if corpus_tokens else 0
    index_gb = chunks * (dim * 4 + 1500) / 1e9  # float32 vectors + ~1.5 KB text/metadata per chunk
    one_time_embed = corpus_tokens * (1 + overlap) / 1000 * p["embed_per_1k"]
    monthly_queries = queries_per_day * 30
    llm_queries = monthly_queries * (1 - cache_hit_rate)
    prompt_tokens = context_tokens + 400
    llm = llm_queries * (prompt_tokens / 1000 * p["llm_in_per_1k"] + answer_tokens / 1000 * p["llm_out_per_1k"])
    query_embed = monthly_queries * 30 / 1000 * p["embed_per_1k"]
    rr = monthly_queries / 1000 * p["rerank_per_1k_queries"] if rerank else 0.0
    vdb = max(p["vector_base_month"], index_gb * 1.5 * p["vector_gb_month"] * 30) if chunks else 0.0
    reembed = one_time_embed * reembed_per_month
    monthly = llm + query_embed + rr + vdb + reembed
    peak_qps = queries_per_day / 86400 * 5
    return {
        "inputs": {"docs": docs, "avg_pages": avg_pages, "queries_per_day": queries_per_day,
                   "tokens_per_page": tokens_per_page, "chunk_tokens": chunk_tokens, "dim": dim,
                   "context_tokens": context_tokens, "answer_tokens": answer_tokens,
                   "cache_hit_rate": cache_hit_rate},
        "corpus_tokens": int(corpus_tokens), "chunks": chunks, "index_gb": round(index_gb, 3),
        "peak_qps_est": round(peak_qps, 2),
        "one_time_embedding_usd": round(one_time_embed, 2),
        "monthly_usd": {"llm": round(llm, 2), "query_embeddings": round(query_embed, 2),
                        "reranking": round(rr, 2), "vector_db": round(vdb, 2), "re_embedding": round(reembed, 2),
                        "total": round(monthly, 2)},
        "cost_per_1k_queries_usd": round(monthly / monthly_queries * 1000, 3) if monthly_queries else 0.0,
        "prices": p,
        "notes": ["Prices are illustrative; replace them with your provider's current list prices.",
                  "LLM tokens dominate: cut context_tokens (better reranking, compression) before anything else.",
                  "Peak QPS assumes 5x the daily average."],
    }


def recommend(req: dict) -> dict:
    """Choose a pattern, components and store from a requirements dict, with reasons."""
    docs = int(req.get("documents", req.get("docs", 1000)))
    pages = float(req.get("avg_pages", 5))
    qpd = float(req.get("queries_per_day", 1000))
    reasons, extras = [], []
    flags = {k: bool(req.get(k)) for k in ("multi_tenant", "acl", "multi_hop", "relationships", "multi_step",
                                           "tools", "images", "streaming_answers", "self_hosted",
                                           "existing_postgres", "hierarchical", "exact_terms")}
    sources = req.get("sources") or []
    compliance = [c.lower() for c in req.get("compliance", [])]
    freshness = str(req.get("freshness", "daily")).lower()
    scores = {p: 0.0 for p in PATTERNS}
    scores["basic"] += 1
    if docs * pages > 20000 or qpd > 5000:
        scores["advanced"] += 2
        reasons.append("corpus/traffic size justifies reranking and query rewriting")
    if flags["exact_terms"] or "csv" in req.get("formats", []) or "xlsx" in req.get("formats", []):
        scores["hybrid"] += 3
        reasons.append("exact terms (codes, SKUs, names) need BM25 alongside dense search")
    if flags["multi_step"] or flags["tools"]:
        scores["agentic"] += 4
        reasons.append("multi-step questions or tool use need a planner + verification loop")
    if flags["multi_hop"] or flags["relationships"]:
        scores["graph"] += 4
        reasons.append("relationship / multi-hop questions favour a knowledge graph")
    if flags["images"] or req.get("tables"):
        scores["multimodal"] += 3 if flags["images"] else 1
        reasons.append("images or complex tables need layout-aware, multimodal ingestion")
    if flags["hierarchical"] or pages >= 40:
        scores["hierarchical"] += 3
        reasons.append("long structured documents benefit from summary routing + parent-child chunks")
    if flags["acl"] or len(sources) >= 3 or compliance:
        scores["enterprise"] += 4
        reasons.append("many sources, ACLs or compliance requirements call for the enterprise pattern")
    if freshness in ("realtime", "minutes") or flags["streaming_answers"]:
        scores["streaming"] += 3
        reasons.append("fresh data or token streaming needs event-driven ingestion + SSE")
    if flags["multi_tenant"] or int(req.get("tenants", 0)) > 1:
        scores["multi-tenant"] += 5
        reasons.append("multiple customers share infrastructure: tenant isolation is mandatory")
    pattern = max(scores, key=lambda p: (scores[p], -list(PATTERNS).index(p)))
    for p, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        if p != pattern and s >= 3:
            extras.append(p)

    chunks_est = docs * pages * 500 * 1.1 / 400
    if flags["existing_postgres"] and chunks_est < 5e6:
        store, why = "pgvector", "you already run Postgres and the index fits comfortably"
    elif flags["multi_tenant"] or flags["acl"]:
        store = "qdrant" if flags["self_hosted"] else "pinecone"
        why = "strong metadata filtering and namespaces for tenants/ACLs" + \
              (" with self-hosting" if flags["self_hosted"] else " as a managed service")
    elif chunks_est < 200_000 and flags["self_hosted"]:
        store, why = "faiss", "small index, embedded, no extra server"
    elif chunks_est < 200_000:
        store, why = "chroma", "small index; simple to run embedded or as a server"
    elif flags["self_hosted"]:
        store, why = "qdrant", "large self-hosted index with filtering and HNSW"
    else:
        store, why = ("weaviate" if scores["hybrid"] >= 3 else "pinecone"), "large managed index"

    components = list(dict.fromkeys(PATTERNS[pattern]["components"] +
                                    [c for p in extras for c in PATTERNS[p]["components"][:2]]))
    if "pii" in compliance or "gdpr" in compliance or "hipaa" in compliance:
        components += ["PII detection + redaction at ingest", "retention + deletion by source"]
    if compliance:
        components += ["append-only audit log"]
    chunking = "parent_child" if scores["hierarchical"] >= 3 else "markdown" if "md" in req.get("formats", []) \
        else "recursive"
    retrieval = "hybrid (RRF) + cross-encoder rerank" if scores["hybrid"] >= 3 or scores["advanced"] >= 2 \
        else "dense top-k"
    latency = req.get("latency_p95_ms")
    if latency and latency < 1500:
        components.append("response cache + small fast LLM; rerank only top 20")
        reasons.append(f"p95 target {latency} ms leaves little room for multi-stage pipelines")
    cost = estimate(docs, pages, qpd)
    budget = req.get("budget_usd_month")
    budget_note = None
    if budget is not None:
        total = cost["monthly_usd"]["total"]
        budget_note = (f"estimated ${total:,.0f}/month is within the ${budget:,.0f} budget" if total <= budget else
                       f"estimated ${total:,.0f}/month exceeds the ${budget:,.0f} budget: raise cache hit rate, "
                       "cut context tokens, use a smaller model for simple queries")
    return {"pattern": pattern, "also_consider": extras, "summary": PATTERNS[pattern]["summary"],
            "reasons": reasons or ["no special requirements: start with basic RAG and an evaluation set"],
            "components": components, "vector_store": {"name": store, "description": STORES[store], "why": why},
            "chunking": chunking, "retrieval": retrieval, "scores": scores,
            "mermaid": PATTERNS[pattern]["mermaid"], "cost_estimate": cost, "budget": budget_note,
            "next_steps": ["Build a 50-100 question evaluation set from real user questions",
                           "Prototype with the basic pattern, measure recall@k and faithfulness",
                           "Add the components above one at a time, keeping changes that move the metrics"]}


def fence(mermaid: str) -> str:
    return f"```mermaid\n{mermaid}\n```"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recommend", help="recommend an architecture from a requirements JSON file")
    p.add_argument("--requirements", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("diagram", help="print the Mermaid diagram of a pattern")
    p.add_argument("--pattern", required=True, choices=list(PATTERNS))
    p.add_argument("--out", help="write a Markdown file with the fenced diagram")
    p.add_argument("--raw", action="store_true", help="print the diagram without the ``` fence")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("patterns", help="list the patterns")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("estimate", help="estimate size and monthly cost")
    p.add_argument("--docs", type=int, required=True)
    p.add_argument("--avg-pages", type=float, required=True)
    p.add_argument("--queries-per-day", type=float, required=True)
    p.add_argument("--tokens-per-page", type=int, default=500)
    p.add_argument("--chunk-tokens", type=int, default=400)
    p.add_argument("--dim", type=int, default=1536)
    p.add_argument("--context-tokens", type=int, default=3000)
    p.add_argument("--answer-tokens", type=int, default=300)
    p.add_argument("--cache-hit-rate", type=float, default=0.2)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--embed-price", type=float, help="USD per 1k embedding tokens")
    p.add_argument("--llm-in", type=float, help="USD per 1k LLM input tokens")
    p.add_argument("--llm-out", type=float, help="USD per 1k LLM output tokens")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "patterns":
        if a.json:
            _cli.dump({k: {x: v[x] for x in ("summary", "when", "components")} for k, v in PATTERNS.items()})
        else:
            for k, v in PATTERNS.items():
                print(f"{k:<13} {v['summary']}\n{'':<13} when: {v['when']}")
        return 0
    if a.cmd == "diagram":
        pat = PATTERNS[a.pattern]
        md = f"# {a.pattern} RAG\n\n{pat['summary']}\n\n{fence(pat['mermaid'])}\n"
        if a.out:
            Path(a.out).write_text(md, encoding="utf-8")
            print(f"wrote {a.out}")
        if a.json:
            _cli.dump({"pattern": a.pattern, **pat})
        elif not a.out:
            print(pat["mermaid"] if a.raw else fence(pat["mermaid"]))
        return 0
    if a.cmd == "estimate":
        if a.docs < 0 or a.avg_pages < 0 or a.queries_per_day < 0 or not 0 <= a.cache_hit_rate < 1:
            raise ValueError("counts must be >= 0 and --cache-hit-rate in [0, 1)")
        prices = {k: v for k, v in {"embed_per_1k": a.embed_price, "llm_in_per_1k": a.llm_in,
                                    "llm_out_per_1k": a.llm_out}.items() if v is not None}
        est = estimate(a.docs, a.avg_pages, a.queries_per_day, a.tokens_per_page, a.chunk_tokens, dim=a.dim,
                       context_tokens=a.context_tokens, answer_tokens=a.answer_tokens,
                       cache_hit_rate=a.cache_hit_rate, rerank=not a.no_rerank, prices=prices)
        if a.json:
            _cli.dump(est)
            return 0
        m = est["monthly_usd"]
        print(f"corpus: {a.docs:,} docs x {a.avg_pages:g} pages = {est['corpus_tokens']:,} tokens -> "
              f"{est['chunks']:,} chunks, index ~{est['index_gb']} GB (dim {a.dim})")
        print(f"traffic: {a.queries_per_day:,.0f} queries/day, peak ~{est['peak_qps_est']} QPS")
        print(f"one-time embedding: ${est['one_time_embedding_usd']:,.2f}")
        print("monthly: " + ", ".join(f"{k} ${v:,.2f}" for k, v in m.items() if k != "total"))
        print(f"monthly total: ${m['total']:,.2f}  (${est['cost_per_1k_queries_usd']} per 1k queries)")
        for n in est["notes"]:
            print(f"note: {n}")
        return 0
    req = _cli.read_json(a.requirements)
    if not isinstance(req, dict):
        raise ValueError("requirements file must hold a JSON object")
    rec = recommend(req)
    if a.json:
        _cli.dump(rec)
        return 0
    print(f"pattern: {rec['pattern']}  ({rec['summary']})")
    if rec["also_consider"]:
        print(f"also combine: {', '.join(rec['also_consider'])}")
    print("why:\n" + "\n".join(f"  - {r}" for r in rec["reasons"]))
    print(f"vector store: {rec['vector_store']['name']} - {rec['vector_store']['why']}")
    print(f"chunking: {rec['chunking']}; retrieval: {rec['retrieval']}")
    print("components:\n" + "\n".join(f"  - {c}" for c in rec["components"]))
    print(f"\n{fence(rec['mermaid'])}\n")
    m = rec["cost_estimate"]["monthly_usd"]
    print(f"cost estimate: ${m['total']:,.2f}/month (LLM ${m['llm']:,.2f}, vector DB ${m['vector_db']:,.2f}); "
          f"one-time embedding ${rec['cost_estimate']['one_time_embedding_usd']:,.2f}")
    if rec["budget"]:
        print(f"budget: {rec['budget']}")
    print("next steps:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(rec["next_steps"], 1)))
    return 0


if __name__ == "__main__":
    _cli.run(main)
