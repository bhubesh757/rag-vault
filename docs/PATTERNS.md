# RAG patterns at a glance

The full write-up of each pattern (Mermaid diagram, components, data flow,
when to use, trade-offs) lives in
[skills/rag-architecture-design/references/patterns.md](../skills/rag-architecture-design/references/patterns.md).
This page is the one-screen summary for choosing.

| Pattern | Use it when | Main cost | Diagram |
|---|---|---|---|
| Basic | Prototype, small clean corpus, need a baseline number | Poor on exact terms, long docs, permissions | [details](../skills/rag-architecture-design/references/patterns.md#1-basic-rag) |
| Advanced | Default for production: rewrite, rerank, context building, citations | +100-500 ms, more to evaluate | [details](../skills/rag-architecture-design/references/patterns.md#2-advanced-rag) |
| Hybrid | Queries contain codes, ids, names, jargon | Two indexes to keep in sync | [details](../skills/rag-architecture-design/references/patterns.md#3-hybrid-rag) |
| Agentic | Multi-step, comparison or tool-using questions; approvals | 3-10x tokens and latency | [details](../skills/rag-architecture-design/references/patterns.md#4-agentic-rag) |
| Graph | Multi-hop and relationship questions across documents | Extraction cost, schema and entity resolution work | [details](../skills/rag-architecture-design/references/patterns.md#5-graph-rag) |
| Multimodal | Scans, images, diagrams, charts | OCR/vision cost, storage | [details](../skills/rag-architecture-design/references/patterns.md#6-multimodal-rag) |
| Hierarchical | Books, manuals, contracts much longer than a chunk | Summaries at ingest, routing errors | [details](../skills/rag-architecture-design/references/patterns.md#7-hierarchical-rag) |
| Enterprise | SSO, per-document ACLs, audit, many sources | ACL sync, scanning, governance | [details](../skills/rag-architecture-design/references/patterns.md#8-enterprise-rag) |
| Streaming | Chat UIs, live data, time-to-first-token | Harder to check answers before display | [details](../skills/rag-architecture-design/references/patterns.md#9-streaming-rag) |
| Multi-tenant | SaaS serving many customers from one deployment | Isolation testing, noisy neighbours | [details](../skills/rag-architecture-design/references/patterns.md#10-multi-tenant-rag) |

## How to choose

1. Start from **Advanced** unless it is a throwaway prototype (Basic).
2. Add **Hybrid** if any query contains an identifier, code, name or acronym (most do).
3. Add **Enterprise** controls if documents have different readers; add
   **Multi-tenant** if customers share the deployment.
4. Add **Graph** or **Agentic** only when the evaluation set shows multi-hop or
   multi-step questions failing; they are expensive.
5. Add **Hierarchical**, **Multimodal** or **Streaming** when the documents or
   the UI demand it.

Print any diagram, or get a recommendation from a requirements file:

```bash
cd skills/rag-architecture-design
python3 scripts/rag_architect.py diagram --pattern enterprise
python3 scripts/rag_architect.py recommend --requirements references/requirements-template.json
```
