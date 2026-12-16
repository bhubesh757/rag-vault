"""Knowledge graph: in-memory adjacency graph (networkx export optional) and a Neo4j adapter.

    kg = KnowledgeGraph.from_documents(docs)          # heuristic extraction, no network
    kg.resolve_entities(threshold=0.85)               # merge "Acme Inc." into "Acme"
    kg.shortest_path("Maya Chen", "Pune")             # ['Maya Chen', 'Northwind Robotics', 'Helix Sensors', 'Pune']
    print(kg.to_mermaid())
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from .._optional import require
from ..models import Chunk, Document, Relation
from .extract import extract_entities, extract_relations, guess_type, type_from_relation

_SUFFIX = re.compile(r"\b(inc|ltd|llc|corp|corporation|co|gmbh|plc|ag|sa|the)\b\.?", re.I)


def normalize_name(name: str) -> str:
    """Lowercase, drop company suffixes / articles / punctuation (used for matching and resolution)."""
    n = _SUFFIX.sub(" ", name.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", n).split())


class KnowledgeGraph:
    """Directed multi-relation graph of named entities with provenance (doc and chunk ids)."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._alias: dict[str, str] = {}

    # ------------------------------------------------------------ building
    def find(self, name: str) -> str | None:
        """Canonical node name for ``name`` (exact, alias or normalised match), or None."""
        if name in self.nodes:
            return name
        return self._alias.get(name) or self._alias.get(normalize_name(name))

    def add_entity(self, name: str, type: str | None = None, **attrs: Any) -> str:  # noqa: A002
        """Add (or update) an entity; returns its canonical name."""
        name = name.strip()
        canon = self.find(name)
        if canon is None:
            canon = name
            self.nodes[canon] = {"name": canon, "type": type or guess_type(canon), "aliases": [],
                                 "sources": [], "chunks": []}
            self._alias[normalize_name(canon)] = canon
        node = self.nodes[canon]
        if name != canon and name not in node["aliases"]:
            node["aliases"].append(name)
            self._alias[name] = canon
        if type and node["type"] in ("entity", None):
            node["type"] = type
        for key in ("sources", "chunks"):
            for v in attrs.pop(key, []) or []:
                if v not in node[key]:
                    node[key].append(v)
        node.update(attrs)
        return canon

    def add_relation(self, source: str, relation: str, target: str, evidence: str = "",
                     doc_id: str | None = None, chunk_id: str | None = None) -> dict[str, Any]:
        """Add ``source -[relation]-> target`` (entities are created as needed; duplicates merge provenance)."""
        s = self.add_entity(source, type_from_relation(relation, "source"))
        t = self.add_entity(target, type_from_relation(relation, "target"))
        for e in self.edges:
            if e["source"] == s and e["target"] == t and e["relation"] == relation:
                break
        else:
            e = {"source": s, "relation": relation, "target": t, "evidence": evidence, "docs": [], "chunks": []}
            self.edges.append(e)
        if doc_id and doc_id not in e["docs"]:
            e["docs"].append(doc_id)
        if chunk_id and chunk_id not in e["chunks"]:
            e["chunks"].append(chunk_id)
        if evidence and not e["evidence"]:
            e["evidence"] = evidence
        return e

    def add_text(self, text: str, doc_id: str | None = None, chunk_id: str | None = None, llm: Any = None) -> int:
        """Extract entities and relations from ``text`` into the graph; returns the number of relations added."""
        ents = extract_entities(text, llm)
        for e in ents:
            self.add_entity(e.name, e.type, sources=[doc_id] if doc_id else [], chunks=[chunk_id] if chunk_id else [])
        rels = extract_relations(text, ents, llm)
        for r in rels:
            self.add_relation(r.source, r.relation, r.target, r.evidence, doc_id=doc_id, chunk_id=chunk_id)
        return len(rels)

    @classmethod
    def from_documents(cls, docs: Iterable[Document], llm: Any = None) -> "KnowledgeGraph":
        """Build a graph from documents (provenance: document ids)."""
        g = cls()
        for d in docs:
            g.add_text(d.text, doc_id=d.id, llm=llm)
        return g

    @classmethod
    def from_chunks(cls, chunks: Iterable[Chunk], llm: Any = None) -> "KnowledgeGraph":
        """Build a graph from chunks (provenance: chunk and document ids)."""
        g = cls()
        for c in chunks:
            g.add_text(c.text, doc_id=c.doc_id, chunk_id=c.id, llm=llm)
        return g

    def relations(self) -> list[Relation]:
        """Edges as :class:`Relation` models."""
        return [Relation(source=e["source"], relation=e["relation"], target=e["target"], evidence=e["evidence"],
                         doc_id=(e["docs"] or [None])[0], chunk_id=(e["chunks"] or [None])[0]) for e in self.edges]

    # ------------------------------------------------------------ resolution
    def resolve_entities(self, threshold: float = 0.85) -> dict[str, str]:
        """Merge near-duplicate entities (same normalised name, or string similarity >= ``threshold``).

        The node with more edges survives (ties: the shorter name). Returns {merged_name: survivor}.
        """
        degree = {n: 0 for n in self.nodes}
        for e in self.edges:
            degree[e["source"]] += 1
            degree[e["target"]] += 1
        names = sorted(self.nodes, key=lambda n: (-degree[n], len(n), n))
        merged: dict[str, str] = {}
        for i, a in enumerate(names):
            if a in merged:
                continue
            na = normalize_name(a)
            for b in names[i + 1:]:
                if b in merged:
                    continue
                nb = normalize_name(b)
                same = na == nb or (na and nb and SequenceMatcher(None, na, nb).ratio() >= threshold)
                ta, tb = self.nodes[a]["type"], self.nodes[b]["type"]
                if same and (ta == tb or "entity" in (ta, tb)):
                    merged[b] = a
        for loser, keep in merged.items():
            self._merge(loser, keep)
        return merged

    def _merge(self, loser: str, keep: str) -> None:
        node, gone = self.nodes[keep], self.nodes.pop(loser)
        node["aliases"] = sorted({*node["aliases"], loser, *gone["aliases"]})
        for key in ("sources", "chunks"):
            node[key] = list(dict.fromkeys(node[key] + gone[key]))
        for e in self.edges:
            if e["source"] == loser:
                e["source"] = keep
            if e["target"] == loser:
                e["target"] = keep
        uniq: dict[tuple[str, str, str], dict[str, Any]] = {}
        for e in self.edges:
            if e["source"] == e["target"]:
                continue
            k = (e["source"], e["relation"], e["target"])
            if k in uniq:
                uniq[k]["docs"] = list(dict.fromkeys(uniq[k]["docs"] + e["docs"]))
                uniq[k]["chunks"] = list(dict.fromkeys(uniq[k]["chunks"] + e["chunks"]))
            else:
                uniq[k] = e
        self.edges = list(uniq.values())
        for alias, canon in list(self._alias.items()):
            if canon == loser:
                self._alias[alias] = keep
        self._alias[loser] = keep
        self._alias[normalize_name(loser)] = keep

    # ------------------------------------------------------------ queries
    def edges_of(self, name: str) -> list[dict[str, Any]]:
        """Edges touching ``name`` (either direction)."""
        n = self.find(name)
        return [e for e in self.edges if n in (e["source"], e["target"])] if n else []

    def neighbors(self, name: str, relation: str | None = None, direction: str = "both") -> list[str]:
        """Adjacent entity names (``direction``: out, in or both), optionally for one relation."""
        n = self.find(name)
        if n is None:
            return []
        out: list[str] = []
        for e in self.edges:
            if relation and e["relation"] != relation:
                continue
            if direction in ("out", "both") and e["source"] == n:
                out.append(e["target"])
            if direction in ("in", "both") and e["target"] == n:
                out.append(e["source"])
        return list(dict.fromkeys(out))

    def distances(self, start: str | Iterable[str], hops: int = 2) -> dict[str, int]:
        """Breadth-first hop distance from one or more start entities, up to ``hops`` (undirected)."""
        starts = [start] if isinstance(start, str) else list(start)
        dist: dict[str, int] = {}
        queue: deque[str] = deque()
        for s in starts:
            n = self.find(s)
            if n is not None and n not in dist:
                dist[n] = 0
                queue.append(n)
        while queue:
            cur = queue.popleft()
            if dist[cur] >= hops:
                continue
            for nb in self.neighbors(cur):
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        return dist

    def traverse(self, start: str | Iterable[str], hops: int = 2) -> dict[str, Any]:
        """Subgraph within ``hops`` of ``start``: nodes (with hop distance) and the edges between them."""
        dist = self.distances(start, hops)
        nodes = [{"name": n, "type": self.nodes[n]["type"], "hops": d} for n, d in sorted(dist.items(),
                                                                                       key=lambda x: (x[1], x[0]))]
        edges = [{"source": e["source"], "relation": e["relation"], "target": e["target"], "evidence": e["evidence"]}
                 for e in self.edges if e["source"] in dist and e["target"] in dist]
        return {"nodes": nodes, "edges": edges}

    def shortest_path(self, a: str, b: str, max_hops: int = 6) -> list[str]:
        """Entity names on a shortest undirected path from ``a`` to ``b`` ([] if none)."""
        sa, sb = self.find(a), self.find(b)
        if sa is None or sb is None:
            return []
        prev: dict[str, str | None] = {sa: None}
        queue: deque[tuple[str, int]] = deque([(sa, 0)])
        while queue:
            cur, d = queue.popleft()
            if cur == sb:
                path = [cur]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])  # type: ignore[arg-type]
                return path[::-1]
            if d >= max_hops:
                continue
            for nb in self.neighbors(cur):
                if nb not in prev:
                    prev[nb] = cur
                    queue.append((nb, d + 1))
        return []

    def stats(self) -> dict[str, Any]:
        """Node/edge counts, entity types and relation types."""
        types: dict[str, int] = {}
        for n in self.nodes.values():
            types[n["type"]] = types.get(n["type"], 0) + 1
        rels: dict[str, int] = {}
        for e in self.edges:
            rels[e["relation"]] = rels.get(e["relation"], 0) + 1
        return {"nodes": len(self.nodes), "edges": len(self.edges), "types": types, "relations": rels}

    # ------------------------------------------------------------ export / import
    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable dict with ``nodes`` and ``edges``.

        Merged names are exported only as normalised match keys (``alias_keys``), so an
        export lists each real-world entity once under its canonical name.
        """
        nodes = []
        for n in self.nodes.values():
            d = {k: v for k, v in n.items() if k != "aliases"}
            d["alias_keys"] = sorted({normalize_name(a) for a in n.get("aliases", [])} - {normalize_name(n["name"])})
            nodes.append(d)
        return {"nodes": nodes, "edges": [dict(e) for e in self.edges]}

    @classmethod
    def from_json(cls, data: dict[str, Any] | str | Path) -> "KnowledgeGraph":
        """Inverse of :meth:`to_json` (accepts a dict or a JSON file path)."""
        if isinstance(data, (str, Path)):
            data = json.loads(Path(data).read_text(encoding="utf-8"))
        g = cls()
        for n in data.get("nodes", []):
            canon = g.add_entity(n["name"], n.get("type"), sources=n.get("sources", []), chunks=n.get("chunks", []))
            for a in [*n.get("aliases", []), *n.get("alias_keys", [])]:
                g._alias[a] = canon
                g._alias[normalize_name(a)] = canon
            g.nodes[canon]["aliases"] = list(n.get("aliases", []))
        for e in data.get("edges", []):
            edge = g.add_relation(e["source"], e["relation"], e["target"], e.get("evidence", ""))
            edge["docs"], edge["chunks"] = list(e.get("docs", [])), list(e.get("chunks", []))
        return g

    def save(self, path: str | Path) -> None:
        """Write :meth:`to_json` to ``path``."""
        Path(path).write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")

    def to_mermaid(self, max_edges: int = 200) -> str:
        """Mermaid ``graph LR`` diagram of the graph."""
        ids = {n: f"n{i}" for i, n in enumerate(self.nodes)}
        esc = lambda s: s.replace('"', "'")  # noqa: E731
        lines = ["graph LR"]
        lines += [f'  {ids[n]}["{esc(n)}"]' for n in self.nodes]
        lines += [f'  {ids[e["source"]]} -->|{esc(e["relation"])}| {ids[e["target"]]}' for e in self.edges[:max_edges]]
        return "\n".join(lines)

    def to_networkx(self) -> Any:
        """``networkx.MultiDiGraph`` copy (``pip install networkx``)."""
        nx = require("networkx", "networkx", "graph analytics")
        g = nx.MultiDiGraph()
        for n, d in self.nodes.items():
            g.add_node(n, type=d["type"])
        for e in self.edges:
            g.add_edge(e["source"], e["target"], relation=e["relation"], evidence=e["evidence"])
        return g

    def __len__(self) -> int:
        return len(self.nodes)

    def __repr__(self) -> str:
        return f"KnowledgeGraph(nodes={len(self.nodes)}, edges={len(self.edges)})"


class Neo4jGraph:
    """Neo4j-backed graph store with the same building/query methods (``pip install neo4j``).

    Connection from ``NEO4J_URI``/``NEO4J_USER``/``NEO4J_PASSWORD``. Relation names are stored
    as a property of one ``REL`` relationship type, so no user text is ever spliced into Cypher.
    """

    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None,
                 database: str | None = None) -> None:
        neo4j = require("neo4j", "neo4j", "Neo4j graph store")
        self.uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        auth = (user or os.environ.get("NEO4J_USER", "neo4j"), password or os.environ.get("NEO4J_PASSWORD", ""))
        self.database = database or os.environ.get("NEO4J_DATABASE") or None
        self.driver = neo4j.GraphDatabase.driver(self.uri, auth=auth)

    def _run(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self.driver.session(database=self.database) as s:
            return [r.data() for r in s.run(cypher, **params)]

    def add_entity(self, name: str, type: str | None = None, **_: Any) -> str:  # noqa: A002
        self._run("MERGE (n:Entity {name: $name}) SET n.type = coalesce($type, n.type, 'entity')",
                  name=name, type=type)
        return name

    def add_relation(self, source: str, relation: str, target: str, evidence: str = "",
                     doc_id: str | None = None, chunk_id: str | None = None) -> None:
        self._run("MERGE (a:Entity {name: $s}) MERGE (b:Entity {name: $t}) "
                  "MERGE (a)-[r:REL {type: $rel}]->(b) SET r.evidence = $ev, "
                  "r.docs = coalesce(r.docs, []) + CASE WHEN $doc IS NULL THEN [] ELSE [$doc] END, "
                  "r.chunks = coalesce(r.chunks, []) + CASE WHEN $chunk IS NULL THEN [] ELSE [$chunk] END",
                  s=source, t=target, rel=relation, ev=evidence, doc=doc_id, chunk=chunk_id)

    def import_graph(self, kg: KnowledgeGraph) -> int:
        """Copy an in-memory graph into Neo4j; returns the number of edges written."""
        for n, d in kg.nodes.items():
            self.add_entity(n, d["type"])
        for e in kg.edges:
            self.add_relation(e["source"], e["relation"], e["target"], e["evidence"],
                              (e["docs"] or [None])[0], (e["chunks"] or [None])[0])
        return len(kg.edges)

    def neighbors(self, name: str, relation: str | None = None) -> list[str]:
        rows = self._run("MATCH (a:Entity {name: $n})-[r:REL]-(b:Entity) "
                         "WHERE $rel IS NULL OR r.type = $rel RETURN DISTINCT b.name AS name", n=name, rel=relation)
        return [r["name"] for r in rows]

    def shortest_path(self, a: str, b: str, max_hops: int = 6) -> list[str]:
        hops = max(1, min(int(max_hops), 15))
        rows = self._run(f"MATCH p = shortestPath((x:Entity {{name: $a}})-[:REL*..{hops}]-(y:Entity {{name: $b}})) "
                         "RETURN [n IN nodes(p) | n.name] AS names", a=a, b=b)
        return rows[0]["names"] if rows else []

    def close(self) -> None:
        self.driver.close()
