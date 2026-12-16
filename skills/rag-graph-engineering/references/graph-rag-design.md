# Graph RAG design notes

## Schema design

Start from the questions, not the documents. For each multi-hop question, write
the path it needs (`Person -MEMBER_OF-> Team -OWNS-> Product -SUPPLIED_BY-> Supplier`).
The union of these paths is the schema. Typical sizes: 5-10 entity types,
5-15 relation types. Give each relation a direction and allowed source/target types.

```json
{
  "entities": ["Person", "Team", "Product", "Supplier", "Incident"],
  "relations": {
    "REPORTS_TO": ["Person", "Person"],
    "MEMBER_OF": ["Person", "Team"],
    "OWNS": ["Team", "Product"],
    "SUPPLIED_BY": ["Product", "Supplier"],
    "AFFECTED": ["Incident", "Product"]
  }
}
```

## LLM extraction

- Pass the schema and one chunk at a time; ask for JSON; validate types and
  direction in code; drop anything outside the schema.
- Record `chunk_id` on every relation (and on entity mentions).
- Cache extraction results by (chunk sha256, prompt version, model).
- Cost: one LLM call per chunk; run only on chunks likely to contain relations
  (filter by entity mentions first).

## Entity resolution

1. Normalise: case, whitespace, punctuation, titles (Dr., Inc., Ltd.).
2. Alias table from the source (HR system ids, product SKUs) beats any heuristic.
3. Similarity (token Jaccard or embedding cosine) above a threshold within the same
   type; never merge across types.
4. Keep a merge log and make merges reversible.

## Traversal

- Seed entities: match question n-grams against node names and aliases.
- Breadth-first up to `hops` (default 2) with a node cap (for example 50).
- Score paths (shorter and higher-confidence edges first); collect the chunks
  behind the top paths as evidence.
- `shortest_path(a, b)` for "how is A related to B" questions.

## Hybrid with vectors

`GraphVectorHybrid(graph_retriever, dense)`: run both, merge by chunk id with RRF,
so the answer has both the relational chain and the descriptive passages.

## Neo4j

Environment: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`. Use parameters, never
string concatenation:

```cypher
// upsert
MERGE (a:Entity {name: $src, type: $src_type})
MERGE (b:Entity {name: $dst, type: $dst_type})
MERGE (a)-[r:REL {type: $rel}]->(b)
SET r.chunk_ids = coalesce(r.chunk_ids, []) + $chunk_id

// 2-hop neighbourhood with provenance
MATCH p = (s:Entity {name: $seed})-[*1..2]-(n)
RETURN p LIMIT 50

// how are two entities connected
MATCH p = shortestPath((a:Entity {name: $a})-[*..4]-(b:Entity {name: $b}))
RETURN p
```

Create indexes on `Entity(name)` and `Entity(type)`. For tenancy add a `tenant`
property to nodes and relations and filter on it in every query.

## Evaluation

| Metric | How |
|---|---|
| Extraction precision | Sample 50 edges, check against the source chunk |
| Resolution accuracy | Sample merges and non-merges |
| Multi-hop answer accuracy | Labelled multi-hop questions, compare to vector-only RAG |
| Citation correctness | Cited chunks contain the traversed relations |
| Latency | Traversal + merge time at p95 |
