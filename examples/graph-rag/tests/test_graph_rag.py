"""Tests for the graph RAG example (mock mode, no network)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RAGKIT_OFFLINE", "1")  # mock tests never download tiktoken encodings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_rag import GraphRAG, KnowledgeGraph  # noqa: E402

QUESTIONS = json.loads((Path(__file__).resolve().parents[1] / "sample_docs" / "questions.json").read_text())


class GraphRAGTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = GraphRAG.build(mock=True)

    def test_graph_extracted(self):
        s = self.g.kg.stats()
        self.assertGreaterEqual(s["edges"], 12)
        for rel in ("acquired", "ceo_of", "reports_to", "made_by", "located_in"):
            self.assertIn(rel, s["relations"])

    def test_multi_hop_answers(self):
        for q in QUESTIONS:
            with self.subTest(q=q["question"]):
                ans = self.g.ask(q["question"])
                self.assertIn(q["expect"], ans.answer)
                self.assertTrue(ans.citations)

    def test_graph_beats_vector_only(self):
        graph = sum(q["expect"] in self.g.ask(q["question"]).answer for q in QUESTIONS)
        vector = sum(q["expect"] in self.g.baseline(q["question"]).answer for q in QUESTIONS)
        self.assertGreater(graph, vector)

    def test_path_crosses_documents(self):
        ans = self.g.ask("Who is the CEO of the company that acquired Helix Sensors?")
        docs = {c.chunk_id.split("#")[0].rsplit("-", 1)[0] for c in ans.citations}
        self.assertEqual(docs, {"companies", "people"})
        self.assertEqual(len(self.g.path("Who is the CEO of the company that acquired Helix Sensors?")), 2)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kg.json"
            self.g.save(p)
            kg = KnowledgeGraph.from_json(p)
            self.assertEqual(kg.stats()["edges"], self.g.kg.stats()["edges"])
            self.assertEqual(kg.shortest_path("Priya Nair", "Maya Chen"),
                             self.g.kg.shortest_path("Priya Nair", "Maya Chen"))


if __name__ == "__main__":
    unittest.main()
