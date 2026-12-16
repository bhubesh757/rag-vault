"""Graph RAG (extraction, resolution, traversal, multi-hop) and the agentic workflow."""
import json
import sys
import unittest
from unittest import mock

from tests.unit._helpers import (TempDirTestCase, attr, has, hit_id, make_chunk, name_of,
                                 strings_in, write_corpus)

from ragkit.graph.extract import extract_entities, extract_relations
from ragkit.graph.kg import KnowledgeGraph
from ragkit.models import Document

TEXT = ("Alice Chen is the CEO of Northwind Robotics. Bob Singh works at Northwind Robotics. "
        "Northwind Robotics acquired Acme Sensors. Acme Sensors is located in Lyon. "
        "The X2 Controller depends on Acme Sensors.")


def rel_tuple(r):
    if isinstance(r, (tuple, list)):
        return tuple(str(x) for x in r[:3])
    return (str(attr(r, "source", "subject", "head", "src")), str(attr(r, "relation", "predicate", "type", "rel")),
            str(attr(r, "target", "object", "tail", "dst")))


class ExtractTests(unittest.TestCase):
    def test_entities(self):
        ents = {name_of(e) for e in extract_entities(TEXT)}
        for e in ["Alice Chen", "Northwind Robotics", "Acme Sensors", "Lyon", "Bob Singh"]:
            self.assertIn(e, ents)
        self.assertNotIn("The", ents)

    def test_relations(self):
        ents = extract_entities(TEXT)
        rels = [rel_tuple(r) for r in extract_relations(TEXT, ents)]
        pairs = {(s, o) for s, _, o in rels}
        self.assertIn(("Alice Chen", "Northwind Robotics"), pairs)
        self.assertIn(("Bob Singh", "Northwind Robotics"), pairs)
        self.assertIn(("Northwind Robotics", "Acme Sensors"), pairs)
        self.assertIn(("Acme Sensors", "Lyon"), pairs)
        ceo = [r for r in rels if r[0] == "Alice Chen" and r[2] == "Northwind Robotics"][0]
        self.assertIn("ceo", ceo[1].lower())
        acq = [r for r in rels if r[0] == "Northwind Robotics" and r[2] == "Acme Sensors"][0]
        self.assertIn("acquir", acq[1].lower())


class KGTests(unittest.TestCase):
    def kg(self):
        g = KnowledgeGraph()
        for e in ["Alice Chen", "Northwind Robotics", "Acme Sensors", "Lyon"]:
            g.add_entity(e)
        g.add_relation("Alice Chen", "ceo_of", "Northwind Robotics")
        g.add_relation("Northwind Robotics", "acquired", "Acme Sensors")
        g.add_relation("Acme Sensors", "located_in", "Lyon")
        return g

    def test_neighbors_and_traverse(self):
        g = self.kg()
        self.assertIn("Northwind Robotics", {name_of(n) for n in g.neighbors("Alice Chen")})
        one = strings_in(g.traverse("Alice Chen", hops=1))
        two = strings_in(g.traverse("Alice Chen", hops=2))
        self.assertIn("Northwind Robotics", one)
        self.assertNotIn("Acme Sensors", one)
        self.assertIn("Acme Sensors", two)
        self.assertNotIn("Lyon", two)
        self.assertIn("Lyon", strings_in(g.traverse("Alice Chen", hops=3)))

    def test_shortest_path(self):
        path = [name_of(x) for x in self.kg().shortest_path("Alice Chen", "Lyon")]
        self.assertEqual(path, ["Alice Chen", "Northwind Robotics", "Acme Sensors", "Lyon"])
        g = self.kg()
        g.add_entity("Island")
        self.assertFalse(g.shortest_path("Alice Chen", "Island"))

    def test_entity_resolution_merges_variants(self):
        g = self.kg()
        g.add_entity("Northwind Robotics Inc.")
        g.add_relation("Bob Singh", "works_at", "Northwind Robotics Inc.")
        g.resolve_entities(threshold=0.8)
        js = json.loads(json.dumps(g.to_json(), default=str))
        # Only node *names* count: an export may keep merged variants as aliases of the survivor.
        names = [str(n.get("name", n.get("id", ""))) if isinstance(n, dict) else name_of(n) for n in js["nodes"]]
        variants = [n for n in names if n in ("Northwind Robotics", "Northwind Robotics Inc.")]
        self.assertEqual(len(variants), 1, f"variants were not merged into one entity: {names}")
        survivor = variants[0]
        nb = {name_of(n) for n in g.neighbors(survivor)}
        self.assertTrue({"Alice Chen", "Bob Singh"} <= nb, nb)
        endpoints = {e.get("source") for e in js["edges"]} | {e.get("target") for e in js["edges"]}
        loser = ({"Northwind Robotics", "Northwind Robotics Inc."} - {survivor}).pop()
        self.assertNotIn(loser, endpoints, "edges still point at the merged-away variant")
        # distinct entities stay distinct
        self.assertIn("Acme Sensors", names)
        self.assertIn("Alice Chen", names)

    def test_exports(self):
        g = self.kg()
        mer = g.to_mermaid()
        self.assertTrue(mer.lstrip().startswith(("graph", "flowchart")))
        self.assertIn("acquired", mer)
        js = g.to_json()
        json.dumps(js)  # serialisable
        self.assertIn("Lyon", strings_in(js))

    def test_from_documents(self):
        g = KnowledgeGraph.from_documents([Document(id="t", text=TEXT, source="t.md")])
        self.assertIn("Northwind Robotics", strings_in(g.to_json()))
        path = [name_of(x) for x in g.shortest_path("Alice Chen", "Lyon")]
        self.assertEqual(path[0], "Alice Chen")
        self.assertEqual(path[-1], "Lyon")

    @unittest.skipUnless(has("networkx"), "networkx not installed")
    def test_networkx_export(self):
        fn = getattr(self.kg(), "to_networkx", None)
        if fn is None:
            self.skipTest("no to_networkx")
        nx_g = fn()
        self.assertGreaterEqual(nx_g.number_of_nodes(), 4)


class GraphRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            make_chunk("org#0", "Alice Chen is the CEO of Northwind Robotics."),
            make_chunk("acq#0", "Northwind Robotics acquired Acme Sensors in 2023."),
            make_chunk("loc#0", "Acme Sensors is located in Lyon."),
            make_chunk("misc#0", "The cafeteria serves vegetarian food on Fridays."),
        ]
        docs = [Document(id=c.doc_id, text=c.text, source=c.doc_id + ".md") for c in self.chunks]
        self.kg = KnowledgeGraph.from_documents(docs)

    def test_multi_hop_retrieval(self):
        from ragkit.graph.retriever import GraphRetriever
        gr = GraphRetriever(self.kg, self.chunks)
        ids = {hit_id(h) for h in gr.search("Who is the CEO of the company that acquired Acme Sensors?", hops=2)}
        self.assertIn("acq#0", ids)
        self.assertIn("org#0", ids)
        self.assertNotIn("misc#0", ids)

    def test_multi_hop_answer_mock(self):
        from ragkit.graph.retriever import GraphRetriever, multi_hop_answer
        from ragkit.llm.base import MockLLM
        gr = GraphRetriever(self.kg, self.chunks)
        try:
            ans = multi_hop_answer("Who is the CEO of the company that acquired Acme Sensors?", gr, MockLLM())
        except TypeError:
            ans = multi_hop_answer("Who is the CEO of the company that acquired Acme Sensors?",
                                   graph_retriever=gr, llm=MockLLM())
        text = ans.answer if hasattr(ans, "answer") else str(attr(ans, "answer", default=ans))
        self.assertIn("Alice Chen", text)


class AgenticTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        from ragkit.pipeline import RAGPipeline
        self.p = RAGPipeline.mock()
        self.p.ingest([str(write_corpus(self.tmp / "docs"))])
        self.q = "How many days do customers have to request a refund?"

    def build(self, **kw):
        from ragkit.agentic.workflow import build_agentic_rag
        from ragkit.llm.base import MockLLM
        return build_agentic_rag(self.p, llm=MockLLM(), checkpoint_path=str(self.tmp / "cp.db"), **kw)

    def check_result(self, out):
        self.assertIsInstance(out, dict)
        self.assertIn("30 days", str(out.get("answer")))
        cits = out.get("citations") or []
        self.assertTrue(cits, f"no citations in {sorted(out)}")
        self.assertIn("refunds.md", json.dumps(cits, default=lambda o: o.model_dump()
                                               if hasattr(o, "model_dump") else str(o)))

    @unittest.skipUnless(has("langgraph"), "langgraph not installed")
    def test_langgraph_path(self):
        g = self.build()
        self.assertNotEqual(type(g).__name__, "FallbackGraph")
        self.check_result(g.invoke({"question": self.q}, thread_id="lg-1"))

    def test_fallback_path(self):
        blocked = {m: None for m in list(sys.modules) if m == "langgraph" or m.startswith("langgraph.")}
        blocked.update({"langgraph": None, "langgraph.graph": None, "langgraph.checkpoint": None})
        with mock.patch.dict(sys.modules, blocked):
            g = self.build()
            self.assertEqual(type(g).__name__, "FallbackGraph")
            out = g.invoke({"question": self.q}, thread_id="fb-1")
        self.check_result(out)
        trace = str(out.get("trace") or out.get("steps") or out.get("nodes") or "")
        for node in ("plan", "retrieve", "generate"):
            self.assertIn(node, trace, f"fallback did not run node {node}")

    def test_fallback_checkpoint_resume_after_approval(self):
        blocked = {"langgraph": None, "langgraph.graph": None, "langgraph.checkpoint": None}
        with mock.patch.dict(sys.modules, blocked):
            g = self.build(require_approval=True)
            first = g.invoke({"question": self.q}, thread_id="t-approve")
            status = json.dumps(first, default=str).lower()
            self.assertTrue("approv" in status or "pending" in status or "review" in status, first)
            self.assertTrue((self.tmp / "cp.db").exists(), "no checkpoint written")
            g2 = self.build(require_approval=True)  # new process, same checkpoint file
            out = g2.invoke({"approved": True}, thread_id="t-approve")
        self.check_result(out)


if __name__ == "__main__":
    unittest.main()
