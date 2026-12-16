#!/usr/bin/env python3
"""Chunk documents and embed them in batches with a chosen provider, a persistent cache and JSONL output.

Examples:
    python3 embedding_generator.py ../../../shared/sample_corpus --provider mock --out vectors.jsonl
    python3 embedding_generator.py docs/ --provider mock --batch 16 --cache emb.db --out vectors.jsonl
    OPENAI_API_KEY=... python3 embedding_generator.py docs/ --provider openai --model text-embedding-3-small --dim 512
    python3 embedding_generator.py docs/ --provider sentence-transformers --model BAAI/bge-small-en-v1.5

Providers: mock (deterministic, offline), openai, azure, sentence-transformers,
huggingface. Keys come from the environment only. The cache (SQLite) is keyed
on (model, version, dim, sha256(text)), so a second run re-embeds nothing that
did not change. --contextual prepends the title/section header (contextual
retrieval) before embedding. Exit 3 when the provider's package is missing.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

from ragkit.chunking import chunk_documents
from ragkit.embeddings import PROVIDERS, get_embedder, validate_dims
from ragkit.retrieval.context import contextualize

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", metavar="PATH")
    ap.add_argument("--provider", default="mock", choices=[p for p in PROVIDERS if p != "hash"])
    ap.add_argument("--model")
    ap.add_argument("--dim", type=int, help="output dimension (mock, or OpenAI text-embedding-3 models)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cache", help="SQLite cache file")
    ap.add_argument("--out", help="write vectors as JSONL here")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--contextual", action="store_true", help="embed with a title/section header prepended")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.batch < 1:
        raise ValueError("--batch must be >= 1")
    docs = _cli.load_docs([a.path])
    chunks = [c for c in chunk_documents(docs, a.strategy, size=a.size, overlap=a.overlap)
              if not c.metadata.get("is_parent")]
    emb = get_embedder(a.provider, model=a.model, dim=a.dim, batch_size=a.batch, cache_path=a.cache)
    texts = [contextualize(c) if a.contextual else c.text for c in chunks]
    t0 = time.perf_counter()
    vectors = []
    for i in range(0, len(texts), a.batch):
        vectors.extend(emb.embed(texts[i:i + a.batch]))
    secs = time.perf_counter() - t0
    validate_dims(vectors, emb.dim)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for c, v in zip(chunks, vectors):
                f.write(json.dumps({"id": c.id, "doc_id": c.doc_id, "source": c.metadata.get("source"),
                                    "model": emb.name, "version": emb.version, "dim": len(v),
                                    "vector": [round(x, 7) for x in v]}) + "\n")
    stats = emb.stats() if hasattr(emb, "stats") else None
    result = {"provider": a.provider, "model": emb.name, "dim": emb.dim, "documents": len(docs),
              "chunks": len(chunks), "batches": -(-len(texts) // a.batch) if texts else 0,
              "seconds": round(secs, 3), "per_second": round(len(texts) / secs, 1) if secs else None,
              "cache": stats, "out": a.out}
    if a.json:
        _cli.dump(result)
    else:
        print(f"embedded {len(chunks)} chunks from {len(docs)} documents with {emb.name} (dim {emb.dim}) "
              f"in {secs:.2f}s, {result['batches']} batches of <= {a.batch}")
        if stats:
            print(f"cache {a.cache}: {stats['hits']} hits, {stats['misses']} misses, {stats['entries']} entries")
        if a.out:
            print(f"wrote {a.out}")
    if hasattr(emb, "close"):
        emb.close()
    return 0


if __name__ == "__main__":
    _cli.run(main)
