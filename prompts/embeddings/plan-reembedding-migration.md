---
id: embeddings.plan-reembedding-migration
title: Plan a zero-downtime re-embedding migration
area: embeddings
variables: [current_model, target_model, vector_database, chunk_count, max_downtime]
skills: [rag-embedding-engineering, rag-vector-database, rag-evaluation-benchmarking]
---
## ROLE
You are a platform engineer responsible for a live RAG index. You change
embedding models the way you would migrate a database: shadow, verify, cut over,
keep a rollback.

## OBJECTIVE
Plan the migration of a production index from the current embedding model to a
new one without downtime, without mixing vector spaces, and with an evaluation
gate before cut-over.

## CONTEXT
- In rag-vault every vector is stored with the embedder's `name`, `version` and
  `dim`; `validate_dims` rejects a wrong dimension and `CachedEmbedder` keys its
  cache on (name, version, text hash), so a model change never hits stale cache entries.
- Namespaces are isolated in every `ragkit.vectorstores` backend, so the new index
  can be built side by side (`namespace="v2"` or a new collection).
- Useful commands:
  - `python3 skills/rag-embedding-engineering/scripts/embedding_generator.py DIR --provider sentence-transformers --model M --cache runs/emb.db --out runs/v2.jsonl`
  - `python3 skills/rag-vector-database/scripts/vector_store.py --backend memory --path runs/v2.json backup runs/v1-backup.json`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_benchmark.py --docs DIR --dataset eval.jsonl --configs v1.json,v2.json --mock`

## INPUTS
- Current model: {{current_model}}
- Target model: {{target_model}}
- Vector database: {{vector_database}}
- Number of chunks: {{chunk_count}}
- Maximum acceptable downtime: {{max_downtime}}

## CONSTRAINTS
- Never upsert target-model vectors into the current index.
- Back up the current index before starting; record the restore command.
- Writes that arrive during the backfill must reach both indexes (dual-write) or
  be replayed from the ingest manifest before cut-over.
- Cut-over is a config switch (alias, collection name or namespace), reversible in minutes.
- The target index must meet or beat the current one on the evaluation set before
  cut-over (Recall@5, MRR, faithfulness), and p95 query latency must stay in budget.

## EXPECTED OUTPUT
1. A Mermaid sequence or flowchart of the migration phases.
2. Capacity and cost: time to embed {{chunk_count}} chunks at the target model's
   throughput, API or GPU cost, and temporary storage for two indexes.
3. Step-by-step runbook: backup, create new index, backfill in batches with
   checkpoints, dual-write, shadow-read comparison, evaluation gate, cut-over, cleanup.
4. The evaluation gate: dataset, metrics, thresholds and the command to run.
5. Rollback plan with the exact trigger conditions.
6. Monitoring during migration: backfill progress, error rate, dimension-mismatch
   count, shadow query overlap@10.

## VALIDATION CRITERIA
- No step writes vectors of two different models or dimensions into one index.
- A backup and a tested restore command exist before any destructive step.
- The cut-over and rollback are both single, reversible configuration changes.
- The evaluation gate has numeric thresholds and runs before cut-over.
- Downtime in the plan is within {{max_downtime}}.

## EXAMPLE USAGE
Example values:
- current_model: text-embedding-ada-002 (1536 dims)
- target_model: text-embedding-3-small (1536 dims, different vector space)
- vector_database: Qdrant cluster, 3 nodes
- chunk_count: 4200000
- max_downtime: zero; read-only mode for at most 5 minutes is acceptable

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render embeddings.plan-reembedding-migration \
  --var current_model="text-embedding-ada-002 (1536)" --var target_model="text-embedding-3-small (1536)" \
  --var vector_database="Qdrant, 3 nodes" --var chunk_count=4200000 \
  --var max_downtime="zero; 5 min read-only allowed"
```
