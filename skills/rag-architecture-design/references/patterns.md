# RAG architecture patterns

Ten patterns, from simplest to most specialised. Each section has a Mermaid
diagram, the components, the data flow, when to use it and the trade-offs.
Patterns compose: name a base pattern plus add-ons (for example "Advanced +
Hybrid + Multi-tenant").

| # | Pattern | Base for | Typical p95 | Relative cost |
|---|---|---|---|---|
| 1 | [Basic](#1-basic-rag) | Prototypes | 1-2 s | 1x |
| 2 | [Advanced](#2-advanced-rag) | Most production systems | 2-3 s | 1.3x |
| 3 | [Hybrid](#3-hybrid-rag) | Corpora with codes, ids, names | +50-100 ms | 1.4x |
| 4 | [Agentic](#4-agentic-rag) | Multi-step research questions | 5-30 s | 3-10x |
| 5 | [Graph](#5-graph-rag) | Multi-hop, relationship questions | 2-5 s | 2-4x (extraction) |
| 6 | [Multimodal](#6-multimodal-rag) | Scans, images, diagrams | 2-4 s | 2-3x |
| 7 | [Hierarchical](#7-hierarchical-rag) | Very long documents | 2-4 s | 1.5x |
| 8 | [Enterprise](#8-enterprise-rag) | SSO, ACLs, audit, many sources | 2-3 s | 1.5-2x |
| 9 | [Streaming](#9-streaming-rag) | Chat UIs, live data | TTFT < 1 s | 1.1x |
| 10 | [Multi-tenant](#10-multi-tenant-rag) | SaaS with many customers | 2-3 s | 1.2x per tenant mix |

Every diagram below can be printed with
`python3 scripts/rag_architect.py diagram --pattern <name>`.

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

**Components**: loader, chunker, embedding model, vector store, LLM.
ragkit: `RAGPipeline.mock()` is exactly this.

**Data flow**: (1) load documents, (2) split into chunks, (3) embed, (4) upsert;
query: (5) embed the question, (6) top-k cosine search, (7) stuff chunks into
the prompt, (8) generate.

**When to use**: proof of concept, small clean corpus (< 10k chunks), internal
users, to get a baseline number for the evaluation set.

**Trade-offs**: fastest to build and cheapest to run; fails on exact-term queries,
long documents, multi-part questions, permissions and citations. No reranking, so
k must be small or noise drowns the answer.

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

**Components**: structure parser, cleaner, deduplicator, manifest for incremental
updates, structure-aware chunker, embedder, vector store with metadata, query
rewriter, reranker, context builder, citation-aware prompt, citation verifier.

**Data flow**: ingest adds parsing, cleaning, dedupe and a manifest; query adds
rewrite (standalone question from chat history), wide retrieval, reranking,
token-budgeted context with `[chunk_id]` labels, and a post-check that every cited
id was in the context.

**When to use**: the default for production. Real users, real documents, answers
that must be right and cited.

**Trade-offs**: +100-500 ms for rewrite and rerank; more moving parts to evaluate.
Large quality gain per hour of work, mostly from reranking and better chunking.

---

## 3. Hybrid RAG

```mermaid
flowchart LR
    Q[Question] --> F{Same filter for both}
    F --> BM[BM25 keyword search]
    F --> DS[Dense vector search]
    BM --> RRF["Reciprocal rank fusion, k=60"]
    DS --> RRF
    RRF --> RR[Rerank top 30-50]
    RR --> CTX[Context] --> LLM[LLM answer]
    IDX[(Inverted index)] --> BM
    VS[(Vector store)] --> DS
```

**Components**: BM25 (or engine-native sparse) index kept in sync with the vector
store, dense retriever, fusion (RRF default, weighted optional), reranker.
ragkit: `BM25Index`, `DenseRetriever`, `HybridRetriever(mode="rrf")`.

**Data flow**: each chunk is written to both indexes with the same id; at query
time both retrievers run in parallel with the same metadata filter, results are
fused by rank, deduplicated by chunk id and reranked.

**When to use**: queries contain product codes, error codes, ticket ids, names,
acronyms, legal references, or the corpus has domain jargon the embedding model
has not seen.

**Trade-offs**: two indexes to keep consistent (deletes too); +20-100 ms; RRF
needs no score calibration but ignores score magnitude; weighted fusion can be
better but needs tuning per corpus.

---

## 4. Agentic RAG

```mermaid
flowchart TD
    Q[Question] --> PL[Plan sub-questions]
    PL --> RT[Retrieve per sub-question]
    RT --> RS[Research: follow-up queries and tools]
    RS --> RK[Rerank evidence]
    RK --> GN[Generate draft]
    GN --> VF{Verify claims against evidence}
    VF -->|"unsupported, retries left"| RT
    VF -->|"needs approval"| HR[Human review]
    VF -->|"supported"| A[Answer with citations]
    HR --> A
    CP[(Checkpoints)] -.-> PL
    CP -.-> GN
```

**Components**: planner, retrieval agent, research agent (tool calls), reranker,
answer generator, verifier (reflection), human-in-the-loop node, checkpoint store.
ragkit: `build_agentic_rag(...)` (LangGraph `StateGraph` or `FallbackGraph`).

**Data flow**: the planner splits the question, each sub-question is retrieved
and researched, evidence is reranked and merged, the draft is verified claim by
claim; unsupported claims trigger one more retrieval round or are dropped; side
effects wait for human approval; state is checkpointed after every node.

**When to use**: comparisons, multi-part and research questions, questions that
need tools (databases, APIs, tickets), workflows that must pause for approval.

**Trade-offs**: 3-10x tokens and latency; harder to test and to bound. Always set
step limits, timeouts and a verifier. Use a fixed pipeline when the steps are known.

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

**Components**: entity and relation extractor (patterns or LLM with a fixed
schema), entity resolver, graph store (in-memory, networkx or Neo4j), graph
retriever, vector retriever, merger. ragkit: `ragkit.graph.extract`,
`KnowledgeGraph`, `Neo4jGraph`, `GraphRetriever`, `GraphVectorHybrid`, `multi_hop_answer`.

**Data flow**: chunks feed both the vector store and the extractor; extracted
triples carry the source chunk id; resolution merges aliases; at query time seed
entities are found in the question, the graph is traversed within a hop limit,
and the chunks behind the traversed edges are merged with dense hits.

**When to use**: "who reports to", "which X depend on Y", org charts, supply
chains, dependency maps, compliance lineage, any question that joins facts from
different documents.

**Trade-offs**: extraction cost (LLM per chunk) and quality risk; schema design
effort; entity resolution errors propagate. Large win on multi-hop questions,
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

**Components**: OCR (`pytesseract` in ragkit loaders) or a vision model, table
extractor, captioner or image embedder (CLIP-style), object storage for page
images, multimodal LLM.

**Data flow**: each page yields text chunks (OCR when no text layer), table
chunks and figure captions or image vectors, all linked to page number and image
URI; retrieval returns mixed hits; the LLM gets text plus the relevant page images.

**When to use**: scanned documents, forms, slides, engineering drawings, product
photos, charts where the answer is in the picture.

**Trade-offs**: OCR errors and cost; bigger storage; multimodal LLM calls are
slower and pricier. Keep page images for citations so users can check the source.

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

**Components**: multi-level summariser, one index per level (or one index with a
`level` field), router, parent-child chunker. ragkit: `parent_child` chunking
strategy, `expand_to_parents`.

**Data flow**: at ingest, documents are summarised per document and per section;
leaves are small chunks linked to their parent section. At query time, search
narrows from documents to sections to leaves, then expands the best leaves to
their parent sections for context.

**When to use**: books, manuals, contracts, regulations, codebases - documents
far longer than any chunk, where the right section matters more than the right sentence.

**Trade-offs**: summarisation cost at ingest and re-summarisation on updates;
routing errors at the top level are unrecoverable, so keep a flat fallback search.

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
    GW --> AZ["Resolve groups and tenant from token"]
    AZ --> RET[Retrieve with ACL filter]
    V --> RET
    RET --> GEN[Generate with citations]
    GEN --> OUT[Output checks: PII, links]
    OUT --> U
    GEN --> AU
    OBS[Tracing and metrics] -.-> GEN
```

**Components**: source connectors, security scanners (injection, poisoning, PII,
secrets), ACL and classification metadata, SSO / identity provider, gateway,
ACL-aware retriever, audit log, observability, governance (data retention, legal hold).
ragkit: `ragkit.security.*`, `acl.filter_for_user`, `audit.AuditLog`, `serving.api`.

**Data flow**: connectors pull documents with their ACLs; scanners quarantine
risky content; chunks carry `tenant`, `acl`, `classification`; the user's groups
come from the token and become a retrieval filter; every query and answer is audited.

**When to use**: internal assistants in regulated or large organisations, any
corpus with per-document permissions.

**Trade-offs**: ACL sync is the hard part (permission changes must reach the index
quickly); more latency from scanning and checks; higher build cost. Never
substitute post-generation filtering for retrieval-time ACLs.

---

## 9. Streaming RAG

```mermaid
sequenceDiagram
    participant C as Client
    participant A as RAG API
    participant R as Retriever
    participant L as LLM
    C->>A: POST /v1/query/stream
    A->>R: retrieve and rerank
    R-->>A: chunks with ids
    A-->>C: event sources (citations first)
    A->>L: prompt with context, stream=true
    loop tokens
        L-->>A: token
        A-->>C: event token
    end
    A-->>C: event done (usage, latency)
```

**Components**: SSE or WebSocket endpoint, streaming LLM client, early citation
event, incremental index updates (queue + workers) for live data.
ragkit: `RAGPipeline.stream`, `POST /v1/query/stream`, `IngestQueue`.

**Data flow**: retrieval completes first and sources are sent immediately; tokens
stream as generated; a final event carries usage and latency. On the ingest side,
change events go through a queue so new documents are searchable in minutes.

**When to use**: chat UIs (time-to-first-token matters more than total latency),
live feeds (tickets, news, logs).

**Trade-offs**: harder to post-check the full answer before the user sees it
(verify citations at the end and mark unsupported ones); proxies and load
balancers must allow long-lived connections; output filters must work on chunks.

---

## 10. Multi-tenant RAG

```mermaid
flowchart LR
    K[API key or token] --> AUTH[Auth: key to tenant and groups]
    AUTH --> FIL["Filter: tenant = T and acl any-of groups"]
    Q[Question] --> FIL
    FIL --> RET[Retrieve]
    subgraph Store
        NS1[(Namespace tenant A)]
        NS2[(Namespace tenant B)]
    end
    NS1 --> RET
    NS2 -.->|"never crossed"| RET
    RET --> CACHE{Cache key includes tenant}
    CACHE --> LLM[Answer]
    LLM --> MET[Per-tenant usage and cost]
```

**Components**: identity-to-tenant mapping, per-tenant namespace or mandatory
tenant filter, per-tenant cache keys, quotas and rate limits, per-tenant metrics
and billing, tenant lifecycle (onboard, re-index, offboard and delete).
ragkit: `serving.api` (tenant forced into every filter), store namespaces,
`acl.assert_tenant_isolation`, `tenant_isolation_test.py`.

**Data flow**: the tenant comes from the credential, never the request body; it
selects the namespace (or is added to the filter) for every retriever, cache and
log; usage is metered per tenant.

**When to use**: SaaS products serving many customers from one deployment.

**Isolation options**:

| Option | Isolation | Cost | Use when |
|---|---|---|---|
| Shared index + tenant filter | Logical | Lowest | Many small tenants |
| Namespace / partition per tenant | Strong logical | Low | Default |
| Collection or index per tenant | Physical | Medium | Large or regulated tenants |
| Deployment per tenant | Full | High | Contractual isolation |

**Trade-offs**: noisy neighbours, uneven tenant sizes, per-tenant re-indexing;
isolation must be tested in CI with cross-tenant queries.

---

## Composing patterns

| Product | Composition |
|---|---|
| Internal policy assistant | Advanced + Hybrid + Enterprise |
| Customer support SaaS | Advanced + Hybrid + Multi-tenant + Streaming |
| Engineering knowledge base | Advanced + Hybrid + Hierarchical |
| Due-diligence research tool | Agentic + Graph + Enterprise |
| Field service with manuals and photos | Advanced + Multimodal + Hierarchical |
