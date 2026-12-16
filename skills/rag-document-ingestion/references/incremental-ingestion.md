# Incremental ingestion, versioning and retries

## Manifest

`ragkit.ingestion.manifest.IngestManifest(path)` stores one JSON entry per source:

```json
{
  "docs/refund_policy.md": {
    "sha256": "9f2c...",
    "version": 3,
    "chunk_ids": ["refund_policy#0", "refund_policy#1"],
    "ingested_at": "2026-12-01T02:00:11Z"
  }
}
```

`plan(docs)` compares the current documents with the manifest:

| State | Condition | Action |
|---|---|---|
| new | source not in manifest | chunk, embed, upsert, add entry (version 1) |
| changed | sha256 differs | delete old chunk ids, chunk, embed, upsert, version + 1 |
| unchanged | sha256 equal | nothing |
| removed | in manifest, not in current sources | delete chunk ids, drop entry |

Write the manifest **after** the store operations succeed, so a crash re-runs the
same plan instead of losing work. Upserts by stable chunk id make re-runs idempotent.

## Hash what matters

Hash the cleaned text. If ACLs or tenant can change without the text changing,
include them in the hash (or keep a separate `acl_hash`), otherwise a permission
change never reaches the index.

## Deletes

- Delete by id list from the manifest, or `store.delete_where({"doc_id": id})`.
- Also delete from the BM25 index, the graph (edges whose provenance is the doc)
  and any response cache entries that cited it (or bump the index version in the cache key).

## Versioning options

| Option | Use when |
|---|---|
| Replace (default) | Users want the current truth only |
| Keep versions with `valid_from` / `valid_to` metadata and filter on date | Policies, regulations, "what did the policy say in March?" |
| Separate namespace per release | Product docs per software version |

## Retries

`with_retry(fn, attempts=3, backoff=0.5)` retries with exponential backoff
(0.5 s, 1 s, 2 s). Retry network errors, HTTP 429 and 5xx. Do not retry parse
errors or 4xx other than 429; log, skip and report them.

## Backfills and re-ingest

- Backfill: run the pipeline over the full source with an empty manifest into a
  new namespace, evaluate, then switch.
- Re-ingest one source: delete its manifest entry and run again.
- Changing the chunker or embedding model invalidates everything: treat it as a
  migration (new namespace), not as an incremental run.

## Metrics per run

new, changed, unchanged, removed, failed counts; duration; documents per second;
tokens embedded; chunks upserted/deleted; quarantined documents. Alert when
`failed / total > 2%` or when `removed` spikes (a connector may have lost access).
