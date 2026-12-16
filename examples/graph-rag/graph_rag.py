"""Graph RAG: extract entities and relations, build a knowledge graph, traverse it, fuse with vector retrieval, answer multi-hop questions.

    from graph_rag import GraphRAG
    g = GraphRAG.build(mock=True)
    ans = g.ask("Who is the CEO of the company that acquired Helix Sensors?")
    g.baseline("...")      # vector-only answer, for comparison

Facts needed for a multi-hop question often sit in different documents
(acquisitions in companies.md, executives in people.md). Vector search finds
chunks similar to the question; the graph follows the relations between them.
"""
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _ensure_ragkit() -> None:
    candidates = []
    if os.environ.get("RAG_VAULT_HOME"):
        candidates.append(Path(os.environ["RAG_VAULT_HOME"]).expanduser() / "shared")
    candidates += [p / "shared" for p in HERE.parents]
    for c in candidates:
        if (c / "ragkit" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return


_ensure_ragkit()

from ragkit.chunking import chunk_documents  # noqa: E402
from ragkit.embeddings import get_embedder  # noqa: E402
from ragkit.generation import generate_answer  # noqa: E402
from ragkit.graph import GraphRetriever, GraphVectorHybrid, KnowledgeGraph, multi_hop_answer  # noqa: E402
from ragkit.ingestion import load_path  # noqa: E402
from ragkit.llm import MockLLM, get_llm  # noqa: E402
from ragkit.models import Answer  # noqa: E402
from ragkit.retrieval import DenseRetriever  # noqa: E402
from ragkit.vectorstores import get_store  # noqa: E402


class GraphRAG:
    def __init__(self, kg: KnowledgeGraph, chunks: list, dense: DenseRetriever, llm: Any, hops: int = 2) -> None:
        self.kg, self.chunks, self.dense, self.llm, self.hops = kg, chunks, dense, llm, hops
        self.graph = GraphRetriever(kg, chunks, hops=hops)
        self.hybrid = GraphVectorHybrid(self.graph, dense)

    @classmethod
    def build(cls, docs: str | Path = HERE / "sample_docs", mock: bool = True, hops: int = 2) -> "GraphRAG":
        documents = [d for d in load_path(Path(docs)) if d.metadata.get("format") == "markdown"]
        chunks = chunk_documents(documents, "recursive", size=400, overlap=0)
        llm = MockLLM() if mock else get_llm(os.environ.get("LLM_PROVIDER", "openai"))
        kg = KnowledgeGraph.from_chunks(chunks, llm=None if mock else llm)
        kg.resolve_entities()
        embedder = get_embedder("mock" if mock else os.environ.get("EMBEDDING_PROVIDER", "openai"))
        store = get_store("memory")
        store.upsert(chunks, embedder.embed([c.text for c in chunks]))
        return cls(kg, chunks, DenseRetriever(store, embedder), llm, hops)

    def ask(self, question: str, k: int = 6) -> Answer:
        """Multi-hop answer: follow the best relation path, cite the chunk behind every hop."""
        return multi_hop_answer(question, self.graph, llm=self.llm, k=k, hops=self.hops, dense=self.dense)

    def baseline(self, question: str, k: int = 3) -> Answer:
        """Vector-only RAG over the same chunks, for comparison."""
        return generate_answer(question, self.dense.search(question, k=k), self.llm)

    def path(self, question: str) -> list[str]:
        p = self.graph.best_path(question, self.hops) or []
        return [f"{e['source']} -[{e['relation']}]-> {e['target']}" for e, _ in p]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.kg.to_json(), indent=2), encoding="utf-8")
