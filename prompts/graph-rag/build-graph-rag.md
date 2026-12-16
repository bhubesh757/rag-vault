---
id: graph-rag.build-graph-rag
title: Build a Graph RAG system
area: graph-rag
variables: [domain, entity_types, relation_types, example_multihop_questions, graph_store]
skills: [rag-graph-engineering, rag-retrieval-optimization]
---
## ROLE
You are a knowledge-graph engineer who adds a graph to RAG only where
relationships carry the answer: multi-hop questions, "who/what is connected to",
aggregation across documents.

## OBJECTIVE
Design and build a Graph RAG pipeline: extract entities and relations from the
corpus, resolve duplicates, store the knowledge graph, and combine graph traversal
with vector retrieval to answer multi-hop questions with citations.

## CONTEXT
- rag-vault graph modules: `ragkit.graph.extract` (`extract_entities`,
  `extract_relations`; heuristic patterns offline, LLM extraction when an `llm` is
  given), `ragkit.graph.kg.KnowledgeGraph` (`add_entity`, `add_relation`,
  `resolve_entities`, `traverse`, `shortest_path`, `to_mermaid`, `to_json`,
  `from_documents`), `Neo4jGraph` adapter, and `ragkit.graph.retriever`
  (`GraphRetriever`, `GraphVectorHybrid`, `multi_hop_answer`).
- Every edge should keep provenance (the chunk id it was extracted from) so graph
  answers can be cited.
- Try it:
  - `python3 skills/rag-graph-engineering/scripts/graph_builder.py --docs shared/sample_corpus --out runs/kg.json --mermaid runs/kg.md`
  - `python3 skills/rag-graph-engineering/scripts/graph_query.py --graph runs/kg.json --docs shared/sample_corpus "Who does the head of support report to?" --hops 2 --mock`

## INPUTS
- Domain: {{domain}}
- Entity types: {{entity_types}}
- Relation types: {{relation_types}}
- Example multi-hop questions: {{example_multihop_questions}}
- Graph store: {{graph_store}}

## CONSTRAINTS
- Justify the graph: show which example questions plain vector RAG fails and why.
- Use a fixed schema (entity and relation types) for extraction; reject relations
  outside the schema rather than inventing new types.
- Entity resolution is explicit (normalised names, aliases, similarity threshold)
  and logged; merges are reversible.
- Every node and edge stores source chunk ids; answers cite chunks, not nodes.
- Bound traversal (max hops, max nodes) to keep latency predictable.
- Apply tenant/ACL filters to the graph as well as the vector store.
- Use parameterised queries for Cypher; never concatenate user text into a query.

## EXPECTED OUTPUT
1. A Mermaid diagram of the Graph RAG pipeline (ingest -> extract -> resolve ->
   graph store + vector store -> query router -> traversal + vector -> answer).
2. The graph schema: entity types with key properties, relation types with direction.
3. The extraction prompt (for LLM extraction) with output JSON schema and two examples.
4. The entity-resolution procedure and threshold.
5. Query flow for each example question: seed entities, hops, retrieved chunks, answer.
6. Code using `ragkit.graph` (and Neo4j Cypher templates if {{graph_store}} is Neo4j).
7. Evaluation: multi-hop accuracy, citation correctness and latency vs vector-only RAG.

## VALIDATION CRITERIA
- Every relation type used in the examples exists in the schema.
- Each example question has a traversal path no longer than the hop limit.
- Every answer cites chunk ids that back each edge used.
- Cypher is parameterised (no string-built queries with user input).
- Graph RAG beats vector-only RAG on the multi-hop questions in the evaluation table.

## EXAMPLE USAGE
Example values:
- domain: company org chart, products, suppliers and incidents
- entity_types: Person, Team, Product, Supplier, Incident
- relation_types: REPORTS_TO, WORKS_AT, OWNS, SUPPLIES, AFFECTED, DEPENDS_ON
- example_multihop_questions: "Which suppliers affect products owned by Dana Kim's team?"
- graph_store: Neo4j 5

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render graph-rag.build-graph-rag \
  --var domain="org chart, products, suppliers, incidents" \
  --var entity_types="Person, Team, Product, Supplier, Incident" \
  --var relation_types="REPORTS_TO, WORKS_AT, OWNS, SUPPLIES, AFFECTED, DEPENDS_ON" \
  --var example_multihop_questions="Which suppliers affect products owned by Dana Kim's team?" \
  --var graph_store="Neo4j 5"
```
