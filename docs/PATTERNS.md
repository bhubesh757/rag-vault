# RAG patterns

Ten RAG architecture patterns, each with a Mermaid flowchart, the components,
the data flow and the trade-offs. Patterns compose: name a base pattern plus
add-ons (for example "Advanced + Hybrid + Multi-tenant").

Longer write-ups (when to use, ragkit modules, isolation options, a sequence
diagram for streaming) are in
[skills/rag-architecture-design/references/patterns.md](../skills/rag-architecture-design/references/patterns.md).
Print any diagram with the architecture tool:

```bash
cd skills/rag-architecture-design
python3 scripts/rag_architect.py diagram --pattern enterprise
python3 scripts/rag_architect.py recommend --requirements references/requirements-template.json
```

| Pattern | Use it when | Main cost | Typical p95 |
|---|---|---|---|
| [Basic](#1-basic-rag) | Prototype, small clean corpus, need a baseline number | Poor on exact terms, long docs, permissions | 1-2 s |
| [Advanced](#2-advanced-rag) | Default for production: rewrite, rerank, context building, citations | +100-500 ms, more to evaluate | 2-3 s |
| [Hybrid](#3-hybrid-rag) | Queries contain codes, ids, names, jargon | Two indexes to keep in sync | +50-100 ms |
| [Agentic](#4-agentic-rag) | Multi-step, comparison or tool-using questions; approvals | 3-10x tokens and latency | 5-30 s |
| [Graph](#5-graph-rag) | Multi-hop and relationship questions across documents | Extraction cost, entity resolution | 2-5 s |
| [Multimodal](#6-multimodal-rag) | Scans, images, diagrams, charts | OCR/vision cost, storage | 2-4 s |
| [Hierarchical](#7-hierarchical-rag) | Books, manuals, contracts much longer than a chunk | Summaries at ingest, routing errors | 2-4 s |
| [Enterprise](#8-enterprise-rag) | SSO, per-document ACLs, audit, many sources | ACL sync, scanning, governance | 2-3 s |
| [Streaming](#9-streaming-rag) | Chat UIs, live data, time-to-first-token | Harder to check answers before display | TTFT < 1 s |
| [Multi-tenant](#10-multi-tenant-rag) | SaaS serving many customers from one deployment | Isolation testing, noisy neighbours | 2-3 s |

## How to choose

1. Start from **Advanced** unless it is a throwaway prototype (Basic).
2. Add **Hybrid** if any query contains an identifier, code, name or acronym (most do).
3. Add **Enterprise** controls if documents have different readers; add
   **Multi-tenant** if customers share the deployment.
4. Add **Graph** or **Agentic** only when the evaluation set shows multi-hop or
   multi-step questions failing; they are expensive.
5. Add **Hierarchical**, **Multimodal** or **Streaming** when the documents or
   the UI demand it.

```mermaid
flowchart TD
    S[Requirements] --> P{"Prototype only?"}
    P -->|yes| B[Basic]
    P -->|no| A[Advanced]
    A --> H{"Exact codes, ids, names in queries?"}
    H -->|yes| HY["+ Hybrid"]
    A --> AC{"Per-document permissions?"}
    AC -->|yes| EN["+ Enterprise"]
    A --> MT{"Many customers in one deployment?"}
    MT -->|yes| MTN["+ Multi-tenant"]
    A --> MH{"Multi-hop or multi-step failing in eval?"}
    MH -->|relations| GR["+ Graph"]
    MH -->|steps or tools| AG["+ Agentic"]
    A --> DOC{"Document or UI shape?"}
    DOC -->|very long docs| HI["+ Hierarchical"]
    DOC -->|scans and images| MM["+ Multimodal"]
    DOC -->|chat UI| ST["+ Streaming"]
```

---

## 1. Basic RAG

```mermaid
flowchart LR
    subgraph Ingest
        D[Documents] --> L[Load and clean] --> C[Fixed or recursive chunks] --> E[Embed]
        E --> V[(Vector store)]
    end
    subgraph Query
        Q[Question] --> QE[Embed question] --> S[Top-k similarity search]
        V --> S
        S --> P[Prompt with chunks] --> G[LLM answer]
    end
```

| Component | Role |
|---|---|
| Loader and cleaner | Read files into text |
| Chunker | Fixed or recursive splits |
| Embedding model | Text to vectors |
| Vector store | Nearest-neighbour search |
| LLM | Answer from the stuffed prompt |

**Data flow**: load -> chunk -> embed -> upsert. Query: embed the question ->
top-k cosine search -> put chunks in the prompt -> generate.

**Trade-offs**: fastest to build and cheapest to run; fails on exact-term
queries, long documents, multi-part questions, permissions and citations. No
reranking, so k must stay small or noise drowns the answer.

---

## 2. Advanced RAG

```mermaid
flowchart LR
    subgraph Ingest
        D[Documents] --> PA[Parse structure and tables] --> CL[Clean and dedupe]
        CL --> CH[Structure-aware chunks with metadata] --> E[Embed]
        E --> V[(Vector store)]
        CH --> M[(Manifest)]
    end
    subgraph Query
        Q[Question] --> RW[Rewrite or decompose]
        RW --> R[Retrieve 30-50 candidates]
        V --> R
        R --> RR[Cross-encoder rerank]
        RR --> CB["Build context: dedupe, order, budget"]
        CB --> G[LLM answer with citations]
        G --> VER[Citation check]
    end
```

| Component | Role |
|---|---|
| Structure parser, cleaner, deduplicator | Clean, structured input |
| Manifest | Incremental updates and deletes |
| Structure-aware chunker | Chunks that follow headings, keep tables whole |
| Query rewriter | Standalone question from chat history, sub-questions |
| Reranker | Reorders a wide candidate set |
| Context builder | Dedupe, order, token budget, `[chunk_id]` labels |
| Citation check | Every cited id must be in the context |

**Data flow**: ingest adds parsing, cleaning, dedupe and a manifest. Query:
rewrite -> wide retrieval -> rerank -> token-budgeted context -> generate with
citations -> verify citations.

**Trade-offs**: +100-500 ms for rewrite and rerank and more parts to evaluate;
the largest quality gain per hour of work, mostly from reranking and chunking.

---

## 3. Hybrid RAG

```mermaid
flowchart LR
    Q[Question] --> F{Same filter for both}
    F --> BM[BM25 keyword search]
    F --> DS[Dense vector search]
    IDX[(Inverted index)] --> BM
    VS[(Vector store)] --> DS
    BM --> RRF["Reciprocal rank fusion, k=60"]
    DS --> RRF
    RRF --> RR[Rerank top 30-50]
    RR --> CTX[Context] --> LLM[LLM answer]
```

| Component | Role |
|---|---|
| BM25 or sparse index | Exact terms: codes, ids, names, acronyms |
| Dense retriever | Paraphrases and meaning |
| Fusion (RRF or weighted) | One ranked list from both |
| Reranker | Final ordering |

**Data flow**: each chunk is written to both indexes with the same id; both
retrievers run in parallel with the same metadata filter; results are fused by
rank, deduplicated by chunk id and reranked.

**Trade-offs**: two indexes to keep consistent (deletes too); +20-100 ms; RRF
needs no score calibration but ignores score magnitude; weighted fusion can be
better but needs tuning per corpus.

---

## 4. Agentic RAG

```mermaid
flowchart TD
    Q[Question] --> PL[Plan sub-questions]
    PL --> RT[Retrieve per sub-question]
    RT --> RS["Research: follow-up queries and tools"]
    RS --> RK[Rerank evidence]
    RK --> GN[Generate draft]
    GN --> VF{Verify claims against evidence}
    VF -->|"unsupported, retries left"| RT
    VF -->|"needs approval"| HR[Human review]
    VF -->|supported| A[Answer with citations]
    HR --> A
    CP[(Checkpoints)] -.-> PL
    CP -.-> GN
```

| Component | Role |
|---|---|
| Planner | Splits the question into steps |
| Retrieval and research nodes | Retrieve per step, call tools |
| Verifier | Checks each claim against evidence, loops on gaps |
| Human review | Approves side effects or low-confidence answers |
| Checkpoint store | Resume after failure, audit the path taken |

**Data flow**: plan -> retrieve and research per sub-question -> rerank and
merge evidence -> draft -> verify; unsupported claims trigger another bounded
round; side effects wait for approval; state is checkpointed after every node.

**Trade-offs**: 3-10x tokens and latency; harder to test and to bound. Always set
step limits, timeouts and a verifier; use a fixed pipeline when the steps are known.

---

## 5. Graph RAG

```mermaid
flowchart LR
    subgraph Build
        D[Documents] --> CK[Chunks] --> EX[Extract entities and relations]
        EX --> ER[Entity resolution] --> KG[(Knowledge graph)]
        CK --> V[(Vector store)]
    end
    subgraph Query
        Q[Question] --> NER[Find seed entities]
        NER --> TR["Traverse 1-3 hops"]
        KG --> TR
        Q --> DS[Dense search]
        V --> DS
        TR --> HY[Merge graph and vector evidence]
        DS --> HY
        HY --> LLM[Answer citing source chunks]
    end
```

| Component | Role |
|---|---|
| Entity and relation extractor | Triples with the source chunk id |
| Entity resolver | Merges aliases ("Northwind", "Northwind Robotics Inc.") |
| Graph store | In-memory, networkx or Neo4j |
| Graph retriever | Seed entities, bounded traversal |
| Merger | Combines graph paths with dense hits |

**Data flow**: chunks feed both the vector store and the extractor; triples keep
their source chunk id; at query time seed entities are found in the question,
the graph is traversed within a hop limit, and the chunks behind the traversed
edges are merged with dense hits.

**Trade-offs**: extraction cost (an LLM call per chunk) and quality risk; schema
design effort; resolution errors propagate. Large win on multi-hop questions,
little or none on single-fact lookups.

---

## 6. Multimodal RAG

```mermaid
flowchart LR
    subgraph Ingest
        PDF[Scanned PDFs and images] --> OCR[OCR or vision model]
        OCR --> TX[Text and table chunks]
        PDF --> IMG[Page and figure images]
        IMG --> CAP[Captions or image embeddings]
        TX --> TE[Text embeddings] --> V[(Vector store)]
        CAP --> V
        IMG --> OBJ[(Object storage)]
    end
    subgraph Query
        Q[Question] --> R[Retrieve text and image hits]
        V --> R
        R --> MM[Multimodal LLM with page images]
        OBJ --> MM
        MM --> A[Answer citing page and figure]
    end
```

| Component | Role |
|---|---|
| OCR or vision model | Text from scans and images |
| Table extractor | Tables as structured chunks |
| Captioner or image embedder | Makes figures searchable |
| Object storage | Page images for the LLM and for citations |
| Multimodal LLM | Reads text and images together |

**Data flow**: each page yields text chunks (OCR when there is no text layer),
table chunks and figure captions or image vectors, all linked to page number and
image URI; retrieval returns mixed hits; the LLM gets text plus page images.

**Trade-offs**: OCR errors and cost; larger storage; multimodal calls are slower
and pricier. Keep page images so users can check the source.

---

## 7. Hierarchical RAG

```mermaid
flowchart TD
    D[Long documents] --> S1[Document summaries]
    D --> S2[Section summaries]
    D --> S3[Leaf chunks]
    S1 --> V1[(Summary index)]
    S2 --> V2[(Section index)]
    S3 --> V3[(Chunk index)]
    Q[Question] --> R1[Route to documents]
    V1 --> R1
    R1 --> R2[Route to sections]
    V2 --> R2
    R2 --> R3[Retrieve leaf chunks within sections]
    V3 --> R3
    R3 --> PE[Expand to parent section]
    PE --> LLM[Answer]
```

| Component | Role |
|---|---|
| Multi-level summariser | Document and section summaries |
| Index per level (or a `level` field) | Search at the right granularity |
| Router | Narrows documents -> sections -> chunks |
| Parent-child chunker | Small chunks for matching, parents for context |

**Data flow**: at ingest, summarise per document and per section; leaves are
small chunks linked to their parent. At query time, narrow from documents to
sections to leaves, then expand the best leaves to their parent sections.

**Trade-offs**: summarisation cost at ingest and on every update; a routing
error at the top level is unrecoverable, so keep a flat fallback search.

---

## 8. Enterprise RAG

```mermaid
flowchart LR
    subgraph Sources
        SP[SharePoint] --> CON[Connectors]
        CF[Confluence] --> CON
        DB[Databases] --> CON
    end
    CON --> SC["Scan: injection, PII, secrets"]
    SC --> ING[Ingest with ACL and classification metadata]
    ING --> V[(Vector store)]
    ING --> AU[(Audit log)]
    U[User via SSO] --> GW["API gateway: authn, rate limit"]
    GW --> AZ[Resolve groups and tenant from token]
    AZ --> RET[Retrieve with ACL filter]
    V --> RET
    RET --> GEN[Generate with citations]
    GEN --> OUT["Output checks: PII, links"]
    OUT --> U
    GEN --> AU
    OBS[Tracing and metrics] -.-> GEN
```

| Component | Role |
|---|---|
| Connectors | Pull documents with their permissions |
| Security scanners | Injection, poisoning, PII, secrets; quarantine |
| SSO and gateway | Identity, rate limits |
| ACL-aware retriever | Filter by the user's groups inside retrieval |
| Audit log and observability | Evidence and operations |

**Data flow**: connectors pull documents and ACLs; scanners quarantine risky
content; chunks carry tenant, acl and classification; the user's groups come
from the token and become a retrieval filter; every query and answer is audited.

**Trade-offs**: ACL sync is the hard part (permission changes must reach the
index quickly); scanning and checks add latency and build cost. Never replace
retrieval-time ACLs with post-generation filtering.

---

## 9. Streaming RAG

```mermaid
flowchart LR
    C[Client] -->|"POST /v1/query/stream"| API[RAG API]
    API --> RET[Retrieve and rerank]
    RET --> SRC["SSE event: sources, citations first"]
    SRC --> C
    RET --> LLM["LLM with stream=true"]
    LLM -->|token events| C
    LLM --> CHK[Check citations at the end]
    CHK -->|"done event: usage, latency, flags"| C
    subgraph Live["Live data"]
        EV[Change events] --> QU[(Queue)] --> WK[Ingest workers] --> IDX[(Index)]
    end
    IDX --> RET
```

| Component | Role |
|---|---|
| SSE or WebSocket endpoint | Pushes events to the client |
| Streaming LLM client | Tokens as they are generated |
| Early sources event | Users see citations before the answer |
| End-of-stream checks | Marks unsupported citations after the fact |
| Queue and workers | New documents searchable within minutes |

**Data flow**: retrieval completes first and sources are sent immediately;
tokens stream as generated; a final event carries usage, latency and check
results. On the ingest side, change events flow through a queue to workers.

**Trade-offs**: the full answer cannot be checked before the user sees it;
proxies and load balancers must allow long-lived connections; output filters
must work on partial text.

---

## 10. Multi-tenant RAG

```mermaid
flowchart LR
    K[API key or token] --> AUTH["Auth: key to tenant and groups"]
    AUTH --> FIL["Filter: tenant = T and acl any-of groups"]
    Q[Question] --> FIL
    FIL --> RET[Retrieve]
    subgraph Store
        NS1[(Namespace tenant A)]
        NS2[(Namespace tenant B)]
    end
    NS1 --> RET
    NS2 -.->|never crossed| RET
    RET --> CACHE{Cache key includes tenant}
    CACHE --> LLM[Answer]
    LLM --> MET[Per-tenant usage and cost]
```

| Component | Role |
|---|---|
| Identity-to-tenant mapping | Tenant from the credential, never the body |
| Namespace or mandatory tenant filter | Isolation in the store |
| Per-tenant cache keys, quotas, rate limits | No cross-tenant answers, no noisy neighbours |
| Per-tenant metrics and billing | Usage and cost |
| Tenant lifecycle | Onboard, re-index, offboard and delete |

**Data flow**: the tenant comes from the credential; it selects the namespace
(or is added to the filter) for every retriever, cache and log; usage is
metered per tenant.

**Trade-offs**: noisy neighbours, uneven tenant sizes, per-tenant re-indexing;
isolation must be tested in CI with cross-tenant queries
(`tenant_isolation_test.py` in `rag-security-engineering`). Options from shared
index + filter (cheapest) to deployment per tenant (strongest) are compared in
the architecture skill's patterns reference.

---

## Composing patterns

| Product | Composition |
|---|---|
| Internal policy assistant | Advanced + Hybrid + Enterprise |
| Customer support SaaS | Advanced + Hybrid + Multi-tenant + Streaming |
| Engineering knowledge base | Advanced + Hybrid + Hierarchical |
| Due-diligence research tool | Agentic + Graph + Enterprise |
| Field service with manuals and photos | Advanced + Multimodal + Hierarchical |
