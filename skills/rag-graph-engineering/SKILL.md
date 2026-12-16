---
name: rag-graph-engineering
description: Builds Graph RAG - entity extraction, relation extraction, knowledge graph construction, entity resolution, graph traversal and shortest paths, graph retrieval, vector plus graph hybrid retrieval, multi-hop question answering with citations, Mermaid graph visualization, and Neo4j storage. Use when questions depend on relationships across documents (who reports to whom, which products depend on a supplier, what is affected by an incident), plain vector RAG fails on multi-hop questions, or someone asks to build a knowledge graph from documents, use Neo4j with RAG, or visualize entities and relations. Includes graph_builder.py and graph_query.py.
---

# RAG graph engineering

Vector search finds passages that look like the question. It cannot join facts
that live in different documents: "Which suppliers affect products owned by
Dana Kim's team?" needs Dana -> team -> products -> suppliers. A knowledge graph
stores those links, with the source chunk of every edge, so the answer can be
traversed and cited.

## When to use

- Multi-hop questions: chains of 2-3 relationships across documents
- Org charts, ownership, supply chains, dependencies, incident impact, lineage
- Aggregations over entities ("all incidents affecting product X")
- Building or visualising a knowledge graph from a corpus; loading it into Neo4j

Do not add a graph for single-fact lookups: measure first. If vector or hybrid
RAG answers the evaluation set, the graph only adds cost.

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 2, 6 and 9 when the pattern is Graph RAG.

## Pipeline

```mermaid
flowchart LR
    subgraph Build
        CH[Chunks] --> EE[Extract entities]
        EE --> RE[Extract relations]
        RE --> ER[Resolve entities]
        ER --> KG[(Knowledge graph)]
        CH --> VS[(Vector store)]
    end
    subgraph Query
        Q[Question] --> SE[Seed entities from question]
        SE --> TR["Traverse up to N hops"]
        KG --> TR
        Q --> DN[Dense or hybrid search]
        VS --> DN
        TR --> MG[Merge evidence chunks]
        DN --> MG
        MG --> AN[Answer citing chunk ids]
    end
```

## Workflow

1. **Prove the need**: collect multi-hop questions that current RAG fails.
2. **Define the schema**: entity types and relation types with direction
   (`Person -REPORTS_TO-> Person`, `Team -OWNS-> Product`). Small and fixed.
3. **Extract**: heuristic patterns for a first pass (`extract_entities`,
   `extract_relations`), an LLM with the fixed schema for real corpora. Every
   relation stores its source chunk id.
4. **Resolve entities**: normalise names, merge aliases above a similarity
   threshold (`resolve_entities(threshold)`); log merges.
5. **Store**: in-memory `KnowledgeGraph` (JSON) for small graphs, Neo4j for large
   or shared ones; export Mermaid to eyeball quality.
6. **Retrieve**: find seed entities in the question, traverse with a hop limit,
   collect the chunks behind traversed edges, merge with dense hits
   (`GraphVectorHybrid`).
7. **Answer and cite** chunk ids, not node names.
8. **Evaluate** multi-hop accuracy and citation correctness against vector-only RAG.

## Decisions

| Decision | Default | Trade-off |
|---|---|---|
| Extraction | Heuristic patterns to start; LLM with fixed schema for production | LLM: better recall, cost per chunk, needs validation |
| Schema | 5-10 entity types, 5-15 relation types | Open schemas produce unusable graphs |
| Entity resolution | Normalised name + alias table + similarity >= 0.85 | Lower merges wrong entities (two "J. Smith") |
| Hops | 2 (max 3) | More hops = exponential growth and noise |
| Store | `KnowledgeGraph` JSON < 100k edges; Neo4j beyond, or when shared | Neo4j adds ops, gives Cypher and scale |
| Hybrid | Graph evidence + dense top-k, merged and deduped | Graph alone misses facts not extracted |
| Provenance | Chunk id on every edge (and node mention) | Without it, graph answers cannot be cited |
| Access control | Filter nodes/edges by tenant and ACL of their source chunks | Graph can leak relations from restricted docs |

## Relation patterns the heuristic extractor knows

"X is the CEO of Y", "X works at Y", "X acquired Y", "X is located in Y",
"X depends on Y" (plus variants such as reports to / owns where implemented).
Capitalised spans become candidate entities. Use it for demos and tests; use LLM
extraction for real text.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Same person appears as 3 nodes | No entity resolution | `resolve_entities`, alias table, normalise case and titles |
| Hairball graph, useless traversal | Open or too broad schema; generic entities | Fixed schema; drop stopword entities ("The Company") |
| Answers cannot be cited | Edges without provenance | Store source chunk ids on every relation |
| Slow queries | Unbounded traversal | Hop and node limits; index seed properties in Neo4j |
| Wrong relation direction | Extraction prompt ambiguous | Declare direction in the schema; validate in code |
| Cypher injection | User text concatenated into queries | Parameterised Cypher only |
| Graph worse than vector RAG | Questions were not multi-hop | Route: graph only for relationship questions |

## Tools

Run from this skill's folder. Mock mode needs no LLM or Neo4j.

```bash
# Build a knowledge graph from documents; write JSON and a Mermaid diagram
python3 scripts/graph_builder.py --docs ../../shared/sample_corpus --out runs/kg.json --mermaid runs/kg.md
# Also load into Neo4j (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD from the environment)
python3 scripts/graph_builder.py --docs ../../shared/sample_corpus --out runs/kg.json --neo4j

# Answer a multi-hop question with graph + vector retrieval
python3 scripts/graph_query.py --graph runs/kg.json --docs ../../shared/sample_corpus "Who does the head of support report to?" --hops 2 --mock
python3 scripts/graph_query.py --graph runs/kg.json --docs ../../shared/sample_corpus "Which company did Northwind acquire?" --hops 1 --mock
```

Library use:

```python
from ragkit.graph.kg import KnowledgeGraph
from ragkit.graph.retriever import GraphRetriever, GraphVectorHybrid

kg = KnowledgeGraph.from_documents(docs)
kg.resolve_entities(threshold=0.85)
print(kg.to_mermaid())
hits = GraphRetriever(kg, chunks).search("Who does Dana Kim report to?", hops=2)
```

Prompt: `graph-rag.build-graph-rag`.

## Connections

- Pattern choice (Graph RAG vs Agentic): `rag-architecture-design`.
- Chunks and provenance come from `rag-document-ingestion` and `rag-chunking-engineering`.
- Dense/hybrid side of the hybrid retriever: `rag-retrieval-optimization`.
- Multi-step planning over graph tools: `rag-agentic-workflows`.
- Extraction prompt templates: `rag-prompt-engineering`.
- ACL filtering of graph results: `rag-security-engineering`.

## Example prompts

- "Build a knowledge graph of people, teams and products from our wiki and show it as a diagram."
- "Answer 'which suppliers affect products owned by Dana's team' with citations."
- "Our RAG fails on questions that need two documents. Would Graph RAG help?"
- "Load the extracted graph into Neo4j and give me Cypher for 2-hop queries."
- "Merge duplicate entities like 'D. Kim' and 'Dana Kim'."

## Further reading

- [references/graph-rag-design.md](references/graph-rag-design.md) - schema design, LLM extraction, entity resolution, Neo4j Cypher templates, evaluation
