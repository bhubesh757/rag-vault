#!/usr/bin/env python3
"""Incremental ingestion: load, scan, chunk, embed and index only new or changed documents, tracked in a manifest.

Examples:
    python3 ingest_pipeline.py ../../../shared/sample_corpus --manifest manifest.json --store-path index.json
    python3 ingest_pipeline.py docs/ --manifest m.json --store-path idx.json --retries 3 --strategy markdown
    python3 ingest_pipeline.py docs/ --manifest m.json --dry-run --json
    python3 ingest_pipeline.py docs/ --manifest m.json --store-path idx.json --tenant acme --acl hr,all

Each run classifies sources as new / changed / unchanged / removed (sha256 of
the text). Changed and removed sources have their old chunks deleted before
new ones are written, so the index never keeps stale versions. Documents with
high-severity prompt-injection findings are quarantined (not indexed) unless
--no-scan. Embedding + upsert is retried with exponential backoff.
"""
import _bootstrap  # noqa: F401

import argparse
import time
from pathlib import Path

from ragkit.chunking import chunk_document
from ragkit.embeddings import get_embedder
from ragkit.ingestion import IngestManifest, clean_text, with_retry
from ragkit.security import injection
from ragkit.vectorstores import InMemoryStore

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", metavar="PATH")
    ap.add_argument("--manifest", required=True, help="JSON manifest file (created when missing)")
    ap.add_argument("--store-path", help="JSON index file for the in-memory vector store")
    ap.add_argument("--namespace", default="default")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--provider", default="mock", help="embedding provider (default mock)")
    ap.add_argument("--cache", help="SQLite embedding cache path")
    ap.add_argument("--tenant", help="tenant tag added to every chunk")
    ap.add_argument("--acl", help="comma-separated groups allowed to read these documents")
    ap.add_argument("--no-scan", action="store_true", help="skip the prompt-injection quarantine")
    ap.add_argument("--clean", action="store_true", help="run the text cleaner before chunking")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, change nothing")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.retries < 1:
        raise ValueError("--retries must be >= 1")
    t0 = time.perf_counter()
    docs = _cli.load_docs([a.path])
    manifest = IngestManifest(a.manifest)
    plan = manifest.plan(docs, scope=[a.path])
    store = InMemoryStore(path=a.store_path) if a.store_path else InMemoryStore()
    embedder = get_embedder(a.provider, cache_path=a.cache)
    summary = {k: len(v) for k, v in plan.items()}
    quarantined, chunks_written, deleted = [], 0, 0
    if not a.dry_run:
        for src in plan["removed"]:
            deleted += store.delete(manifest.chunk_ids(src), namespace=a.namespace)
            manifest.remove(src)
        for doc in plan["changed"]:
            deleted += store.delete(manifest.chunk_ids(doc.source), namespace=a.namespace)
        for doc in plan["new"] + plan["changed"]:
            if not a.no_scan and injection.is_suspicious(doc.text):
                quarantined.append(doc.source)
                manifest.remove(doc.source)
                continue
            if a.clean:
                doc = doc.model_copy(update={"text": clean_text(doc.text)})
            if a.tenant:
                doc.metadata["tenant"] = a.tenant
            if a.acl:
                doc.metadata["acl"] = [g.strip() for g in a.acl.split(",") if g.strip()]
            chunks = [c for c in chunk_document(doc, a.strategy, size=a.size, overlap=a.overlap)
                      if not c.metadata.get("is_parent")]
            if chunks:
                def write(chunks=chunks):
                    vecs = embedder.embed([c.text for c in chunks])
                    return store.upsert(chunks, vecs, namespace=a.namespace)
                with_retry(write, attempts=a.retries)
            chunks_written += len(chunks)
            manifest.record(doc, [c.id for c in chunks])
        manifest.save()
        if a.store_path:
            store.save(a.store_path)
    result = {"path": a.path, "dry_run": a.dry_run, **summary, "chunks_written": chunks_written,
              "chunks_deleted": deleted, "quarantined": quarantined, "index_count": store.count(a.namespace),
              "manifest": str(Path(a.manifest)), "seconds": round(time.perf_counter() - t0, 3),
              "plan": {k: [getattr(d, "source", d) for d in v] for k, v in plan.items()}}
    if a.json:
        _cli.dump(result)
    else:
        print(f"new: {summary['new']}  changed: {summary['changed']}  unchanged: {summary['unchanged']}  "
              f"removed: {summary['removed']}" + ("  (dry run)" if a.dry_run else ""))
        print(f"chunks written: {chunks_written}, deleted: {deleted}, index now holds {result['index_count']} chunks "
              f"in namespace '{a.namespace}' ({result['seconds']}s)")
        for q in quarantined:
            print(f"quarantined (prompt injection): {q}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
