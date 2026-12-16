"""Graph retrieval: entity-anchored traversal, graph + vector hybrid, and multi-hop answering.

``GraphRetriever`` finds the entities named in a question, walks the knowledge
graph ``hops`` steps and returns the chunks that mention the reached entities,
scoring chunks that state an edge between them (and edges whose relation the
question mentions) highest. ``multi_hop_answer`` follows the best relation path
("company that acquired X" -> "CEO of that company") and cites the chunks that
state each hop.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterable

from ..generation import finish_answer, generate_answer
from ..llm.base import IDK, MockLLM
from ..models import Answer, Chunk, SearchHit
from ..retrieval.hybrid import reciprocal_rank_fusion
from ..textutil import STOPWORDS, tokenize
from ..vectorstores.base import Filter, matches_filter
from .kg import KnowledgeGraph

_REL_STOP = {"of", "at", "in", "on", "to", "by", "with", "is"}
_TYPE_HINT = {"who": "person", "whom": "person", "where": "location"}


def _rel_terms(relation: str) -> set[str]:
    words = [w for w in relation.split("_") if w and w not in _REL_STOP]
    terms = set(tokenize(" ".join(words)))
    terms |= {t[:-1] for t in terms if t.endswith("d") and len(t) > 5}  # acquired -> acquire
    return terms


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.I) is not None


class GraphRetriever:
    """Retrieve chunks by walking the knowledge graph from the entities mentioned in the query."""

    def __init__(self, kg: KnowledgeGraph, chunks: Iterable[Chunk], hops: int = 2) -> None:
        self.kg = kg
        self.hops = hops
        self.chunks: dict[str, Chunk] = {c.id: c for c in chunks}
        self.order = {cid: i for i, cid in enumerate(self.chunks)}
        self.entity_chunks: dict[str, list[str]] = {}
        self.chunk_entities: dict[str, set[str]] = {cid: set() for cid in self.chunks}
        for name, node in kg.nodes.items():
            names = [name, *node.get("aliases", [])]
            for cid, c in self.chunks.items():
                if any(_mentions(c.text, n) for n in names):
                    self.entity_chunks.setdefault(name, []).append(cid)
                    self.chunk_entities[cid].add(name)

    def seeds(self, query: str) -> list[str]:
        """Graph entities named in ``query`` (full names or aliases; else distinctive name words)."""
        found = [n for n, node in self.kg.nodes.items()
                 if any(_mentions(query, x) for x in [n, *node.get("aliases", [])])]
        if found:
            return found
        q = set(tokenize(query))
        return [n for n in self.kg.nodes
                if any(len(w) >= 4 and w not in STOPWORDS and w in q for w in tokenize(n))]

    def evidence_chunk(self, edge: dict[str, Any]) -> str | None:
        """Id of the chunk that best states ``edge`` (its provenance, its evidence sentence, or both names)."""
        for cid in edge.get("chunks", []):
            if cid in self.chunks:
                return cid
        ev = " ".join(str(edge.get("evidence", "")).split())
        both = [cid for cid, ents in self.chunk_entities.items() if {edge["source"], edge["target"]} <= ents]
        for cid in both:
            if ev and ev in " ".join(self.chunks[cid].text.split()):
                return cid
        return both[0] if both else None

    def search(self, query: str, hops: int | None = None, k: int = 10,
               filter: Filter | None = None) -> list[SearchHit]:  # noqa: A002
        """Chunks around the query's entities, best first (``retriever="graph"``)."""
        hops = self.hops if hops is None else hops
        dist = self.kg.distances(self.seeds(query), hops)
        if not dist:
            return []
        q = set(tokenize(query))
        scores: dict[str, float] = {}
        for cid, ents in self.chunk_entities.items():
            reached = ents & dist.keys()
            if reached:
                scores[cid] = sum(1.0 / (1 + dist[e]) for e in reached)
        for e in self.kg.edges:
            if e["source"] in dist and e["target"] in dist:
                bonus = 1.0 + (1.0 if _rel_terms(e["relation"]) & q else 0.0)
                cid = self.evidence_chunk(e)
                if cid is not None:
                    scores[cid] = scores.get(cid, 0.0) + bonus
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self.order[kv[0]]))
        out: list[SearchHit] = []
        for cid, s in ranked:
            c = self.chunks[cid]
            if filter and not matches_filter(c.metadata, filter):
                continue
            out.append(SearchHit(chunk=c, score=round(s, 6), retriever="graph", rank=len(out)))
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------ path reasoning
    def best_path(self, question: str, hops: int | None = None) -> list[tuple[dict[str, Any], str]] | None:
        """Best relation path from a question entity: [(edge, node reached), ...] or None.

        Paths are scored by how many question words their relations cover, minus a
        penalty per unrelated hop, plus a bonus when the end node has the type the
        question asks for (who -> person, where -> location).
        """
        hops = self.hops if hops is None else hops
        seeds = self.seeds(question)
        q = set(tokenize(question))
        lead = question.strip().split(" ", 1)[0].lower()
        want = _TYPE_HINT.get(lead)
        best: tuple[float, list[tuple[dict[str, Any], str]]] | None = None

        def walk(node: str, path: list[tuple[dict[str, Any], str]], seen: set[str]) -> None:
            nonlocal best
            if path:
                end = path[-1][1]
                covered = set().union(*(_rel_terms(e["relation"]) & q for e, _ in path))
                useless = sum(1 for e, _ in path if not _rel_terms(e["relation"]) & q)
                if covered and not _mentions(question, end):
                    score = len(covered) - 0.25 * useless - 0.01 * len(path)
                    if want and self.kg.nodes.get(end, {}).get("type") == want:
                        score += 0.5
                    if best is None or score > best[0]:
                        best = (score, list(path))
            if len(path) >= hops:
                return
            for e in self.kg.edges_of(node):
                nxt = e["target"] if e["source"] == node else e["source"]
                if nxt not in seen:
                    walk(nxt, path + [(e, nxt)], seen | {nxt})

        for s in seeds:
            walk(s, [], {s})
        return best[1] if best else None


def _edge_text(e: dict[str, Any]) -> str:
    return f"{e['source']} -{e['relation']}-> {e['target']}"


class GraphVectorHybrid:
    """Fuse graph-traversal hits with dense (or any) retriever hits by reciprocal rank fusion."""

    def __init__(self, graph_retriever: GraphRetriever, dense: Any, weights: tuple[float, float] = (1.0, 1.0),
                 hops: int = 2) -> None:
        self.graph, self.dense, self.weights, self.hops = graph_retriever, dense, weights, hops

    def search(self, query: str, k: int = 5, filter: Filter | None = None,  # noqa: A002
               hops: int | None = None) -> list[SearchHit]:
        g = self.graph.search(query, hops=hops or self.hops, k=max(k * 2, 10), filter=filter)
        d = self.dense.search(query, k=max(k * 2, 10), filter=filter)
        return reciprocal_rank_fusion([g, d], weights=list(self.weights))[:k]


def multi_hop_answer(question: str, graph_retriever: GraphRetriever, llm: Any = None, k: int = 6,
                     hops: int = 2, dense: Any = None, filter: Filter | None = None) -> Answer:  # noqa: A002
    """Answer a multi-hop question by following the best relation path in the graph.

    With a mock (or no) LLM the answer is composed deterministically from the path
    and cites the chunk stating each hop; with a real LLM the path is given to the
    model as a hint alongside the evidence chunks. Falls back to plain graph(+dense)
    retrieval and generation when no path matches the question.
    """
    t0 = time.perf_counter()
    llm = llm or MockLLM()
    path = graph_retriever.best_path(question, hops)
    hits = graph_retriever.search(question, hops=hops, k=k, filter=filter)
    if dense is not None:
        hits = reciprocal_rank_fusion([hits, dense.search(question, k=k, filter=filter)])[:k]
    if not path:
        return generate_answer(question, hits, llm, started=t0, flags=["graph:no_path"])
    evidence: list[SearchHit] = []
    steps: list[str] = []
    for e, _node in path:
        cid = graph_retriever.evidence_chunk(e)
        c = graph_retriever.chunks.get(cid) if cid else None
        if c is None or (filter and not matches_filter(c.metadata, filter)):
            return generate_answer(question, hits, llm, started=t0, flags=["graph:path_not_visible"])
        if all(h.chunk.id != cid for h in evidence):
            evidence.append(SearchHit(chunk=c, score=1.0, retriever="graph", rank=len(evidence)))
        sent = (e.get("evidence") or f"{e['source']} {e['relation'].replace('_', ' ')} {e['target']}").rstrip(". ")
        steps.append(f"{sent} [{cid}]")
    answer_entity = path[-1][1]
    flags = ["graph:path " + " ; ".join(_edge_text(e) for e, _ in path)]
    if getattr(llm, "is_mock", False):
        text = f"{answer_entity} [{evidence[-1].chunk.id}]. " + ". ".join(steps) + "."
        return finish_answer(question, text, evidence, model="mock", input_tokens=0, output_tokens=0,
                             started=t0, flags=flags)
    extra = [h for h in hits if all(h.chunk.id != x.chunk.id for x in evidence)]
    hint = f"{question}\n(Graph path found: {' ; '.join(_edge_text(e) for e, _ in path)})"
    ans = generate_answer(hint, evidence + extra, llm, started=t0, flags=flags)
    ans.question = question
    if IDK in ans.answer:
        ans.flags.append("graph:llm_abstained")
    return ans
