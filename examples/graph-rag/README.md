# Graph RAG

Multi-hop questions need facts that live in different documents: the acquisition is in `companies.md`,
the executives are in `people.md`, the supplier is in `products.md`. Vector search retrieves chunks that
look like the question, so it usually finds only the first hop. This example extracts entities and
relations into a knowledge graph, follows the relation path the question describes, and cites the chunk
behind every hop. Graph hits are fused with dense hits (RRF) for supporting context.

```mermaid
flowchart LR
    D[companies.md<br/>people.md<br/>products.md] --> C[chunk]
    C --> X[extract entities + relations<br/>heuristic or LLM]
    X --> KG[(knowledge graph<br/>entity resolution)]
    C --> E[embed] --> V[(vector store)]
    Q([question]) --> S[seed entities in question]
    S --> T[traverse 1-2 hops<br/>best relation path]
    KG --> T
    Q --> V
    T --> F[RRF: graph + dense]
    V --> F
    F --> A[answer cites the chunk<br/>for every hop]
```

The graph built from the sample documents (`python3 run.py --mock --mermaid`):

```mermaid
graph LR
  NW[Northwind Robotics] -->|located_in| AUS[Austin]
  NW -->|acquired| HS[Helix Sensors]
  HS -->|located_in| PUN[Pune]
  NW -->|partners_with| KL[Kestrel Logistics]
  KL -->|located_in| ROT[Rotterdam]
  MC[Maya Chen] -->|ceo_of| NW
  AR[Arjun Rao] -->|cto_of| NW
  AR -->|reports_to| MC
  PN[Priya Nair] -->|ceo_of| HS
  HVM[Helix Vision Module] -->|made_by| HS
  AP[Atlas Picker] -->|depends_on| HVM
```

## Run

```bash
python3 examples/graph-rag/run.py --mock          # 5 questions, graph RAG vs vector-only, exit 1 on a wrong graph answer
python3 examples/graph-rag/run.py --mock --question "Who does the CEO of Helix Sensors report to?"
python3 -m unittest discover -s examples/graph-rag/tests
```

Expected summary: `graph RAG 5/5 correct, vector-only 1/5`.

| Question | Path |
|---|---|
| Who is the CEO of the company that acquired Helix Sensors? | Northwind Robotics acquired Helix Sensors ; Maya Chen ceo_of Northwind Robotics |
| Where is the company that makes the Helix Vision Module located? | Helix Vision Module made_by Helix Sensors ; Helix Sensors located_in Pune |
| Who does the CTO of Northwind Robotics report to? | Arjun Rao cto_of Northwind Robotics ; Arjun Rao reports_to Maya Chen |
| Where is the partner of Northwind Robotics headquartered? | Northwind Robotics partners_with Kestrel Logistics ; Kestrel Logistics located_in Rotterdam |

## Production notes
- `--mock` uses pattern-based extraction ("X is the CEO of Y", "X acquired Y", "X is located in Y").
  Without `--mock`, a real LLM extracts entities and relations; review a sample of edges before trusting them.
- Keep entity resolution on (`kg.resolve_entities()`): "Northwind" and "Northwind Robotics" must be one node.
- Keep the evidence chunk id on every edge, so answers stay citable and ACL filters still apply.
- For large graphs load the same edges into Neo4j (`skills/rag-graph-engineering/scripts/graph_builder.py --neo4j`).
- Markdown headings that start with a capital letter can be read as part of the first entity in the
  heuristic extractor, which is why the sample headings are lowercase.
