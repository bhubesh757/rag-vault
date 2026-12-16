#!/usr/bin/env python3
"""Build a knowledge graph from documents: extract entities and relations, resolve duplicates, export JSON, Mermaid or Neo4j.

Examples:
    python3 graph_builder.py --docs ../../../shared/sample_corpus --out kg.json --mermaid kg.md
    python3 graph_builder.py --docs docs/ --out kg.json --resolve 0.85 --json
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=... python3 graph_builder.py --docs docs/ --out kg.json --neo4j
    python3 graph_builder.py --docs docs/ --out kg.json --llm openai     # LLM extraction instead of heuristics

Extraction is heuristic by default (capitalised spans + patterns such as
"X is the CEO of Y", "X works at Y", "X acquired Y", "X is located in Y",
"X depends on Y", "X reports to Y"), so it runs offline. Edges keep the chunk
that states them, which graph_query.py cites. --neo4j needs the neo4j driver
(exit 3 when missing).
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from ragkit.chunking import chunk_documents
from ragkit.graph import KnowledgeGraph, Neo4jGraph

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True, help="graph JSON file")
    ap.add_argument("--mermaid", help="write a Markdown file with a Mermaid diagram of the graph")
    ap.add_argument("--max-edges", type=int, default=200, help="edges drawn in the Mermaid diagram")
    ap.add_argument("--resolve", type=float, default=0.85, help="entity-resolution similarity threshold (0 = off)")
    ap.add_argument("--neo4j", action="store_true", help="also import into Neo4j (NEO4J_URI/USER/PASSWORD)")
    ap.add_argument("--llm", help="LLM provider for extraction (default: heuristic)")
    ap.add_argument("--strategy", default="recursive")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.neo4j:
        from ragkit._optional import require
        require("neo4j", "neo4j", "Neo4j graph store")  # fail fast (exit 3) before the build
    docs = _cli.load_docs([a.docs])
    chunks = [c for c in chunk_documents(docs, a.strategy, size=a.size, overlap=a.overlap)
              if not c.metadata.get("is_parent")]
    llm = None
    if a.llm:
        from ragkit.llm import get_llm
        llm = get_llm(a.llm)
    kg = KnowledgeGraph.from_chunks(chunks, llm=llm)
    merged = kg.resolve_entities(a.resolve) if a.resolve > 0 else {}
    data = kg.to_json()
    data["meta"] = {"docs": a.docs, "strategy": a.strategy, "size": a.size, "overlap": a.overlap,
                    "documents": len(docs), "chunks": len(chunks)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(_cli.json.dumps(data, indent=2), encoding="utf-8")
    if a.mermaid:
        Path(a.mermaid).write_text(f"# Knowledge graph\n\n```mermaid\n{kg.to_mermaid(a.max_edges)}\n```\n",
                                   encoding="utf-8")
    imported = None
    if a.neo4j:
        neo = Neo4jGraph()
        try:
            imported = neo.import_graph(kg)
        finally:
            neo.close()
    stats = kg.stats()
    if a.json:
        _cli.dump({"out": a.out, "mermaid": a.mermaid, "stats": stats, "merged": merged, "neo4j_imported": imported})
        return 0
    print(f"built graph from {len(docs)} documents / {len(chunks)} chunks: "
          f"{stats['nodes']} entities, {stats['edges']} relations")
    print("relations: " + ", ".join(f"{k} x{v}" for k, v in sorted(stats["relations"].items(), key=lambda kv: -kv[1])))
    print("entity types: " + ", ".join(f"{k} x{v}" for k, v in sorted(stats["types"].items(), key=lambda kv: -kv[1])))
    if merged:
        print("merged duplicates: " + ", ".join(f"{k} -> {v}" for k, v in list(merged.items())[:10]))
    print(f"wrote {a.out}" + (f" and {a.mermaid}" if a.mermaid else ""))
    if imported is not None:
        print(f"imported {imported} items into Neo4j")
    return 0


if __name__ == "__main__":
    _cli.run(main)
