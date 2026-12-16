# Enterprise hybrid RAG

Four internal sources (HR on SharePoint, engineering on Confluence, sales on Salesforce, support on Zendesk),
each stamped with `department`, `source_system` and an ACL. Retrieval is **BM25 + dense vectors fused with RRF**,
then reranked (cross-encoder when installed, lexical otherwise). A FastAPI app puts it behind **API-key auth**:
each key maps to one tenant and a set of groups, and the caller can never widen those through filters.

```mermaid
flowchart LR
    subgraph Sources
      HR[SharePoint: HR] --> L
      ENG[Confluence: engineering] --> L
      SAL[Salesforce: price list] --> L
      SUP[Zendesk: FAQ] --> L
    end
    L[Load + stamp metadata<br/>department, source_system, acl] --> S[Injection scan<br/>quarantine]
    S --> C[Markdown chunks +<br/>contextual headers]
    C --> V[(Vector index)]
    C --> B[(BM25 index)]
    Q[POST /v1/query<br/>X-API-Key] --> A{Auth: key to<br/>tenant + groups}
    A --> F[ACL + tenant + metadata filter]
    F --> V & B
    V & B --> R[RRF fusion] --> RR[Rerank] --> G[Grounded answer<br/>with citations]
```

## Run

```bash
python3 examples/enterprise-hybrid-rag/run.py --mock        # offline, exits 1 if any check fails
python3 -m unittest discover -s examples/enterprise-hybrid-rag/tests
```

`--mock` uses mock embeddings and a mock LLM; nothing touches the network. The demo makes random API keys
at run time and checks:

| Caller groups | Question | Expected |
|---|---|---|
| hr | annual bonus target | answer from `hr/compensation.md` |
| engineering | annual bonus target | "I don't know" and the compensation chunk is never retrieved |
| engineering | error E-221 | battery temperature |
| sales | Orion AMR list price, `filters={"department": "sales"}` | 42000 |
| support | vacation days | 25 (leave policy is ACL `all`) |
| any | `filters={"tenant": ...}` | 400: callers cannot set tenant |

## Real deployment

```bash
cp examples/enterprise-hybrid-rag/.env.example .env   # fill in provider keys and RAG_API_KEYS
RAG_API_KEYS='{"<random key>": {"tenant": "northwind", "groups": ["hr"]}}' \
  python3 examples/enterprise-hybrid-rag/run.py --serve
curl -s localhost:8000/v1/query -H "X-API-Key: <random key>" -H 'content-type: application/json' \
  -d '{"question": "What is the annual bonus target?"}'
```

Production notes:
- Keep API keys in a secret manager; compare them in constant time (done with `hmac.compare_digest`).
- Derive tenant and groups from the key or the identity provider, never from the request body.
- Allow-list filter keys (`department`, `source_system`, `format`); anything else is a 400.
- Swap the in-memory store for Qdrant/pgvector with payload filters, and `rerank: lexical` for a cross-encoder.
- Every query can be audited (`build_service(audit_path=...)`) with the chunk ids that were retrieved.
