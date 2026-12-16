"""BM25, dense, RRF / weighted fusion, hybrid, reranking, query transforms, context building."""
import unittest

from tests.unit._helpers import attr, hit_id, make_chunk, make_hit, strings_in

from ragkit.embeddings.base import HashEmbedder
from ragkit.models import Chunk, SearchHit
from ragkit.retrieval.bm25 import BM25Index
from ragkit.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion, weighted_fusion
from ragkit.tokens import count_tokens

TEXTS = {
    "a#0": "The refund window is 30 days from the date of purchase.",
    "b#0": "Laptops must use full disk encryption and a 14 character password.",
    "c#0": "The X2 warehouse robot lifts 300 kg and runs for 10 hours per charge.",
    "d#0": "Support tickets are answered within one business day.",
    "e#0": "Refund requests for custom robots are always rejected.",
}


def corpus():
    return [make_chunk(cid, t, index=0, tenant=("globex" if cid == "d#0" else "acme")) for cid, t in TEXTS.items()]


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.idx = BM25Index(corpus())

    def test_ranking(self):
        hits = self.idx.search("warehouse robot battery charge", k=3)
        self.assertEqual(hit_id(hits[0]), "c#0")
        self.assertEqual(hits[0].retriever if hasattr(hits[0], "retriever") else "bm25", "bm25")
        self.assertEqual([h.score for h in hits], sorted([h.score for h in hits], reverse=True))

    def test_idf_rare_term_wins(self):
        # "refund" appears in 2 docs, "encryption" in 1: the rare term dominates
        hits = self.idx.search("refund encryption", k=5)
        self.assertEqual(hit_id(hits[0]), "b#0")

    def test_no_match_and_stopwords(self):
        self.assertEqual(self.idx.search("zyxwvut", k=3), [])
        self.assertEqual(self.idx.search("the and of", k=3), [])
        self.assertEqual(self.idx.search("", k=3), [])

    def test_filter(self):
        hits = self.idx.search("support tickets business day", k=5, filter={"tenant": "acme"})
        self.assertNotIn("d#0", [hit_id(h) for h in hits])

    def test_case_and_punctuation_insensitive(self):
        self.assertEqual(hit_id(self.idx.search("ENCRYPTION!!", k=1)[0]), "b#0")

    def test_empty_index(self):
        self.assertEqual(BM25Index([]).search("anything", k=3), [])


class DenseTests(unittest.TestCase):
    def test_dense_retriever(self):
        from ragkit.retrieval.dense import DenseRetriever
        from ragkit.vectorstores import get_store
        emb = HashEmbedder(dim=128)
        try:
            store = get_store("memory", dim=128)
        except TypeError:
            store = get_store("memory")
        cs = corpus()
        store.upsert(cs, emb.embed([c.text for c in cs]), namespace="t")
        r = DenseRetriever(store, emb, namespace="t")
        hits = r.search("How long is the refund window?", k=2)
        self.assertEqual(hit_id(hits[0]), "a#0")
        hits = r.search("support tickets", k=5, filter={"tenant": "acme"})
        self.assertNotIn("d#0", [hit_id(h) for h in hits])


class FusionTests(unittest.TestCase):
    def lists(self):
        l1 = [make_hit("a#0", "a", 0.9), make_hit("b#0", "b", 0.8), make_hit("c#0", "c", 0.7)]
        l2 = [make_hit("b#0", "b", 12.0, "bm25"), make_hit("c#0", "c", 11.0, "bm25"), make_hit("a#0", "a", 3.0, "bm25")]
        return l1, l2

    def test_rrf_hand_checked(self):
        # ranks start at 1: a = 1/61 + 1/63, b = 1/62 + 1/61, c = 1/63 + 1/62
        fused = reciprocal_rank_fusion(list(self.lists()), k=60)
        self.assertEqual([hit_id(h) for h in fused], ["b#0", "a#0", "c#0"])
        scores = {hit_id(h): h.score for h in fused}
        self.assertAlmostEqual(scores["b#0"], 1 / 62 + 1 / 61, places=9)
        self.assertAlmostEqual(scores["a#0"], 1 / 61 + 1 / 63, places=9)
        self.assertAlmostEqual(scores["c#0"], 1 / 63 + 1 / 62, places=9)

    def test_rrf_union_and_single_list(self):
        l1 = [make_hit("a#0", "a"), make_hit("x#0", "x")]
        l2 = [make_hit("y#0", "y")]
        fused = reciprocal_rank_fusion([l1, l2], k=60)
        self.assertEqual({hit_id(h) for h in fused}, {"a#0", "x#0", "y#0"})
        self.assertEqual(len(fused), 3, "duplicates must be merged")
        self.assertEqual(reciprocal_rank_fusion([], k=60), [])

    def test_weighted_fusion_weights(self):
        l1, l2 = self.lists()
        only_first = weighted_fusion([l1, l2], [1.0, 0.0])
        self.assertEqual([hit_id(h) for h in only_first][:3], ["a#0", "b#0", "c#0"])
        only_second = weighted_fusion([l1, l2], [0.0, 1.0])
        self.assertEqual([hit_id(h) for h in only_second][:3], ["b#0", "c#0", "a#0"])

    def test_hybrid_beats_either(self):
        """gold is rank 2 in both lists, so fusion puts it first."""
        class Stub:
            def __init__(self, ids):
                self.ids = ids

            def search(self, query, k=5, filter=None, **kw):
                return [make_hit(i, i, 1.0 - n * 0.1, rank=n + 1) for n, i in enumerate(self.ids)][:k]

        dense = Stub(["x#0", "gold#0", "y#0"])
        sparse = Stub(["z#0", "gold#0", "w#0"])
        hy = HybridRetriever(dense, sparse, mode="rrf")
        hits = hy.search("q", k=3)
        self.assertEqual(hit_id(hits[0]), "gold#0")
        self.assertNotEqual(hit_id(dense.search("q")[0]), "gold#0")
        self.assertNotEqual(hit_id(sparse.search("q")[0]), "gold#0")

    def test_hybrid_end_to_end_with_bm25(self):
        from ragkit.retrieval.dense import DenseRetriever
        from ragkit.vectorstores import get_store
        emb = HashEmbedder(dim=128)
        try:
            store = get_store("memory", dim=128)
        except TypeError:
            store = get_store("memory")
        cs = corpus()
        store.upsert(cs, emb.embed([c.text for c in cs]))
        hy = HybridRetriever(DenseRetriever(store, emb, namespace="default"), BM25Index(cs), mode="rrf")
        hits = hy.search("disk encryption password", k=3)
        self.assertEqual(hit_id(hits[0]), "b#0")


class RerankTests(unittest.TestCase):
    def test_lexical_reranker_orders_by_query_overlap(self):
        from ragkit.retrieval.rerank import LexicalReranker, Reranker
        rr = LexicalReranker()
        self.assertIsInstance(rr, Reranker)
        hits = [make_hit("d#0", TEXTS["d#0"], 0.9), make_hit("c#0", TEXTS["c#0"], 0.5),
                make_hit("a#0", TEXTS["a#0"], 0.1)]
        out = rr.rerank("refund window 30 days", hits)
        self.assertEqual(hit_id(out[0]), "a#0")
        self.assertEqual(len(out), 3)
        self.assertEqual([h.score for h in out], sorted([h.score for h in out], reverse=True))
        top1 = rr.rerank("refund window 30 days", hits, top_k=1)
        self.assertEqual([hit_id(h) for h in top1], ["a#0"])
        self.assertEqual(rr.rerank("anything", []), [])

    def test_llm_reranker_with_mock(self):
        from ragkit.llm.base import MockLLM
        from ragkit.retrieval.rerank import LLMReranker
        hits = [make_hit("d#0", TEXTS["d#0"]), make_hit("a#0", TEXTS["a#0"])]
        out = LLMReranker(MockLLM()).rerank("refund window", hits)
        self.assertEqual({hit_id(h) for h in out}, {"a#0", "d#0"})


class QueryTransformTests(unittest.TestCase):
    def test_rewrite_resolves_history(self):
        from ragkit.retrieval.query import rewrite
        history = [{"role": "user", "content": "Tell me about the Northwind X2 robot."},
                   {"role": "assistant", "content": "The X2 is a warehouse robot."}]
        out = rewrite("How much does it lift?", history=history)
        self.assertIsInstance(out, str)
        self.assertIn("X2", out, "pronoun not resolved from history")
        self.assertIn("lift", out)
        self.assertIn("refund", rewrite("refund window??").lower())

    def test_multi_query(self):
        from ragkit.retrieval.query import multi_query
        qs = multi_query("How do refunds work for custom robots?", n=3)
        self.assertGreaterEqual(len(qs), 3)
        self.assertEqual(len(set(qs)), len(qs), "multi_query returned duplicates")
        self.assertTrue(all(isinstance(q, str) and q.strip() for q in qs))
        self.assertTrue(any("refund" in q.lower() for q in qs))

    def test_decompose(self):
        from ragkit.retrieval.query import decompose
        parts = decompose("What is the refund window and who is the CEO of Northwind?")
        self.assertGreaterEqual(len(parts), 2)
        joined = " ".join(parts).lower()
        self.assertIn("refund", joined)
        self.assertIn("ceo", joined)
        self.assertEqual(len(decompose("What is the refund window?")), 1)

    def test_hyde_mock(self):
        from ragkit.llm.base import MockLLM
        from ragkit.retrieval.query import hyde
        out = hyde("What is the refund window?", MockLLM())
        self.assertIsInstance(out, str)
        self.assertTrue(out.strip())


class ContextTests(unittest.TestCase):
    def hits(self):
        long = " ".join(["Filler sentence about nothing in particular."] * 40)
        return [make_hit("a#0", TEXTS["a#0"], 0.9), make_hit("dup#0", TEXTS["a#0"], 0.85),
                make_hit("c#0", TEXTS["c#0"], 0.8), make_hit("big#0", long, 0.7),
                make_hit("b#0", TEXTS["b#0"], 0.6)]

    def test_budget_dedupe_and_citation_ids(self):
        from ragkit.retrieval.context import build_context
        b = build_context(self.hits(), max_tokens=80, dedupe=True)
        self.assertLessEqual(b.tokens, 80)
        self.assertLessEqual(count_tokens(b.text), 80 + 10)
        self.assertIn("a#0", b.chunk_ids)
        self.assertNotIn("dup#0", b.chunk_ids, "duplicate text not removed")
        for cid in b.chunk_ids:
            self.assertIn(f"[{cid}]", b.text, f"citation id {cid} not tagged in context")
        self.assertNotIn("big#0", b.chunk_ids)  # too big for the remaining budget
        self.assertIn("b#0", b.chunk_ids, "budget stops at the first big hit instead of skipping it")

    def test_no_dedupe_and_order(self):
        from ragkit.retrieval.context import build_context
        b = build_context(self.hits(), max_tokens=5000, dedupe=False)
        self.assertIn("dup#0", b.chunk_ids)
        self.assertEqual(b.chunk_ids[0], "a#0")  # relevance order
        empty = build_context([], max_tokens=100)
        self.assertEqual(list(empty.chunk_ids), [])
        self.assertEqual(empty.tokens, 0)

    def test_order_by_source(self):
        from ragkit.retrieval.context import build_context
        hs = [make_hit("z#1", "z one", 0.9, index=1), make_hit("a#0", "a zero", 0.8), make_hit("z#0", "z zero", 0.7)]
        b = build_context(hs, max_tokens=500, order="source")
        self.assertLess(b.chunk_ids.index("z#0"), b.chunk_ids.index("z#1"))

    def test_compress_keeps_relevant_sentences(self):
        from ragkit.retrieval.context import compress
        text = ("The cafeteria opens at noon. The refund window is 30 days. "
                "Parking is free on Sundays. Refunds go to the original card.")
        out = compress([make_hit("m#0", text)], "refund window")
        kept = " ".join(h.chunk.text for h in out)
        self.assertIn("refund window is 30 days", kept)
        self.assertNotIn("cafeteria", kept)
        self.assertLess(len(kept), len(text))

    def test_expand_to_parents(self):
        from ragkit.retrieval.context import expand_to_parents
        parent = Chunk(id="d#p0", doc_id="d", text="Parent text with child one and child two.",
                       index=0, start=0, end=41)
        c1 = Chunk(id="d#0", doc_id="d", text="child one", index=0, start=16, end=25, parent_id="d#p0")
        c2 = Chunk(id="d#1", doc_id="d", text="child two", index=1, start=30, end=39, parent_id="d#p0")
        hits = [SearchHit(chunk=c1, score=0.9), SearchHit(chunk=c2, score=0.8)]
        out = expand_to_parents(hits, {"d#p0": parent})
        self.assertEqual([hit_id(h) for h in out], ["d#p0"], "parents must be deduplicated")
        self.assertEqual(out[0].chunk.text, parent.text)
        orphan = SearchHit(chunk=make_chunk("o#0", "orphan"), score=0.1)
        self.assertEqual([hit_id(h) for h in expand_to_parents([orphan], {})], ["o#0"])

    def test_contextual_header(self):
        from ragkit.retrieval.context import contextual_header
        c = make_chunk("hb#3", "Refunds within 30 days.", title="Employee Handbook", section="Refunds")
        h = contextual_header(c)
        self.assertIn("Employee Handbook", h)
        self.assertIn("Refunds", h)


if __name__ == "__main__":
    unittest.main()
