#!/usr/bin/env python3
"""Answer questions over a knowledge graph: entity linking, multi-hop traversal, graph + vector hybrid retrieval, cited answers.

Examples:
    python3 graph_query.py --graph kg.json --docs ../../../shared/sample_corpus "Who is the CEO of Northwind Robotics?" --mock
    python3 graph_query.py --graph kg.json --docs docs/ "Who does Diego Alvarez's manager report to?" --hops 3 --mock
    python3 graph_query.py --graph kg.json --docs docs/ "What does the Atlas Picker depend on?" --json
    python3 graph_query.py --graph kg.json --neighbors "Maya Chen"
    python3 graph_query.py --graph kg.json --path "Diego Alvarez" "Maya Chen"

Use the same --docs (and chunking options) as graph_builder.py so evidence
chunk ids match. The answer shows the relation path it followed and cites the
chunk stating each hop. --mock uses the deterministic mock LLM.
"""
import _bootstrap  # noqa: F401

import argparse

from ragkit.chunking import chunk_documents
from ragkit.embeddings import HashEmbedder
from ragkit.graph import GraphRetriever, KnowledgeGraph, multi_hop_answer
from ragkit.retrieval import DenseRetriever
from ragkit.vectorstores import InMemoryStore

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--graph", required=True, help="graph JSON from graph_builder.py")
    ap.add_argument("--docs", help="the documents the graph was built from (needed for answers)")
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--no-vector", action="store_true", help="graph traversal only (no dense fusion)")
    ap.add_argument("--neighbors", metavar="ENTITY", help="list an entity's relations and exit")
    ap.add_argument("--path", nargs=2, metavar=("A", "B"), help="shortest relation path between two entities")
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    raw = _cli.read_json(a.graph)
    kg = KnowledgeGraph.from_json(raw)
    if a.neighbors:
        name = kg.find(a.neighbors)
        if not name:
            raise ValueError(f"entity not in graph: {a.neighbors}")
        edges = kg.edges_of(name)
        if a.json:
            _cli.dump({"entity": name, "edges": edges})
        else:
            for e in edges:
                print(f"{e['source']} -[{e['relation']}]-> {e['target']}")
        return 0
    if a.path:
        path = kg.shortest_path(*a.path)
        if a.json:
            _cli.dump({"from": a.path[0], "to": a.path[1], "path": path})
        else:
            print(" -> ".join(path) if path else f"no path within 6 hops between {a.path[0]} and {a.path[1]}")
        return 0 if path else 1
    if not a.question:
        ap.error("give a question (or --neighbors / --path)")
    meta = raw.get("meta", {})
    docs_path = a.docs or meta.get("docs")
    if not docs_path:
        raise ValueError("--docs is required (the graph file does not record its documents)")
    docs = _cli.load_docs([docs_path])
    chunks = [c for c in chunk_documents(docs, meta.get("strategy", "recursive"), size=meta.get("size", 500),
                                         overlap=meta.get("overlap", 50)) if not c.metadata.get("is_parent")]
    gr = GraphRetriever(kg, chunks, hops=a.hops)
    dense = None
    if not a.no_vector:
        emb, store = HashEmbedder(), InMemoryStore()
        store.upsert(chunks, emb.embed([c.text for c in chunks]))
        dense = DenseRetriever(store, emb)
    llm = _cli.get_llm_for(a)
    seeds = gr.seeds(a.question)
    ans = multi_hop_answer(a.question, gr, llm=llm, k=a.k, hops=a.hops, dense=dense)
    path = [f for f in ans.flags if f.startswith("graph:path ")]
    if a.json:
        _cli.dump({"question": a.question, "answer": ans.answer, "seed_entities": seeds,
                   "path": path[0][len("graph:path "):] if path else None,
                   "citations": [c.model_dump() for c in ans.citations], "flags": ans.flags,
                   "hits": [_cli.hit_row(h) for h in ans.hits]})
        return 0
    print(f"Q: {a.question}")
    print(f"entities: {', '.join(seeds) or '-'}")
    if path:
        print(f"path: {path[0][len('graph:path '):]}")
    print(f"A: {ans.answer}")
    for c in ans.citations:
        print(f"   [{c.chunk_id}] {c.source}")
    return 0


if __name__ == "__main__":
    _cli.run(main)
