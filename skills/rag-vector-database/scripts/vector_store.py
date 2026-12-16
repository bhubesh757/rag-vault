#!/usr/bin/env python3
"""Manage a vector index on any backend: index a folder, search with filters and namespaces, delete, count, back up and restore.

Examples:
    python3 vector_store.py --backend memory --path index.json index ../../../shared/sample_corpus
    python3 vector_store.py --backend memory --path index.json search "restocking fee" --k 3
    python3 vector_store.py --backend memory --path index.json search "refund" --filter format=markdown --namespace default
    python3 vector_store.py --backend faiss --path faiss_idx index docs/ --namespace tenant-a
    python3 vector_store.py --backend memory --path index.json delete refund-policy-1234abcd#0
    python3 vector_store.py --backend memory --path index.json count
    python3 vector_store.py --backend memory --path index.json backup backup.jsonl.gz
    python3 vector_store.py --backend qdrant --path qdrant_data restore backup.jsonl.gz

Backends: memory (JSON file), faiss (folder), chroma (folder), qdrant (local
folder, or QDRANT_URL), pgvector (PG_DSN), pinecone (PINECONE_API_KEY), weaviate
(WEAVIATE_URL). A backend whose package is missing exits 3 with the pip line.
Use the same --provider for index and search (default: mock embedder).
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.chunking import chunk_documents
from ragkit.embeddings import get_embedder
from ragkit.vectorstores import BACKENDS, get_store
from ragkit.vectorstores.ops import backup, restore

import _cli


def persist(store, path) -> None:
    if path:
        store.save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, default="memory")
    ap.add_argument("--path", help="index file/folder for local backends")
    ap.add_argument("--collection", default="ragkit", help="collection/index/table name for server backends")
    ap.add_argument("--provider", default="mock", help="embedding provider (default mock)")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="chunk, embed and upsert a file or folder")
    p.add_argument("docs")
    p.add_argument("--namespace", default="default")
    p.add_argument("--strategy", default="recursive")
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--overlap", type=int, default=50)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="metadata added to every chunk (tenant, acl)")
    p = sub.add_parser("search", help="semantic search")
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--filter", action="append", metavar="KEY=VALUE")
    p.add_argument("--namespace", default="default")
    p = sub.add_parser("delete", help="delete chunk ids (or --where KEY=VALUE)")
    p.add_argument("ids", nargs="*")
    p.add_argument("--where", action="append", metavar="KEY=VALUE")
    p.add_argument("--namespace", default="default")
    p = sub.add_parser("count", help="count chunks")
    p.add_argument("--namespace", help="one namespace (default: all)")
    p = sub.add_parser("backup", help="export every namespace to JSONL (.gz to compress)")
    p.add_argument("file")
    p = sub.add_parser("restore", help="import a backup into this store")
    p.add_argument("file")
    a = ap.parse_args()

    store = get_store(a.backend, path=a.path, collection=a.collection)
    out: dict = {"backend": a.backend, "command": a.cmd}
    if a.cmd == "index":
        docs = _cli.load_docs([a.docs])
        extra = _cli.parse_filter(a.set) or {}
        for d in docs:
            d.metadata.update(extra)
        chunks = [c for c in chunk_documents(docs, a.strategy, size=a.size, overlap=a.overlap)
                  if not c.metadata.get("is_parent")]
        emb = get_embedder(a.provider)
        n = store.upsert(chunks, emb.embed([c.text for c in chunks]), namespace=a.namespace)
        persist(store, a.path)
        out.update({"documents": len(docs), "upserted": n, "namespace": a.namespace,
                    "count": store.count(a.namespace)})
        msg = f"indexed {len(docs)} documents -> {n} chunks into {a.backend} namespace '{a.namespace}'"
    elif a.cmd == "search":
        flt = _cli.parse_filter(a.filter)
        emb = get_embedder(a.provider)
        hits = store.search(emb.embed_query(a.query), k=a.k, filter=flt, namespace=a.namespace)
        if a.json:
            out.update({"query": a.query, "filter": flt, "namespace": a.namespace,
                        "hits": [_cli.hit_row(h) for h in hits]})
            _cli.dump(out)
        else:
            print(f"{a.backend} search in '{a.namespace}' filter={flt or '-'}")
            _cli.print_hits(hits)
        return 0
    elif a.cmd == "delete":
        if not a.ids and not a.where:
            raise ValueError("give chunk ids or --where KEY=VALUE")
        n = store.delete(a.ids, namespace=a.namespace) if a.ids else 0
        if a.where:
            n += store.delete_where(_cli.parse_filter(a.where), namespace=a.namespace)
        persist(store, a.path)
        out.update({"deleted": n, "count": store.count(a.namespace)})
        msg = f"deleted {n} chunks; {out['count']} left in '{a.namespace}'"
    elif a.cmd == "count":
        nss = [a.namespace] if a.namespace else (store.namespaces() or ["default"])
        out["namespaces"] = {ns: store.count(ns) for ns in nss}
        msg = "\n".join(f"{ns}: {n}" for ns, n in out["namespaces"].items()) + \
              f"\ntotal: {sum(out['namespaces'].values())}"
    elif a.cmd == "backup":
        out["counts"] = backup(store, a.file)
        msg = f"backed up {sum(out['counts'].values())} vectors from {len(out['counts'])} namespace(s) to {a.file}"
    else:
        restore(a.file, store)
        persist(store, a.path)
        out["namespaces"] = {ns: store.count(ns) for ns in store.namespaces()}
        msg = f"restored {sum(out['namespaces'].values())} vectors into {a.backend}: {out['namespaces']}"
    if hasattr(store, "close"):
        store.close()
    if a.json:
        _cli.dump(out)
    else:
        print(msg)
    return 0


if __name__ == "__main__":
    _cli.run(main)
