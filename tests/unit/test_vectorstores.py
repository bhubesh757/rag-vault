"""One contract test run against every installed vector store backend."""
import gc
import unittest

from tests.unit._helpers import bad_input_errors, TempDirTestCase, has, hit_id, make_chunk

from ragkit.embeddings.base import HashEmbedder
from ragkit.vectorstores import get_store
from ragkit.vectorstores.base import VectorStore

DIM = 64
EMB = HashEmbedder(dim=DIM)

ROWS = [
    ("d1#0", "Refunds are accepted within 30 days of purchase.", {"tenant": "acme", "dept": "sales", "acl": ["all"]}),
    ("d1#1", "Custom robots cannot be refunded.", {"tenant": "acme", "dept": "sales", "acl": ["all"]}),
    ("d2#0", "Laptops must use full disk encryption.", {"tenant": "acme", "dept": "it", "acl": ["it"]}),
    ("d3#0", "Salary bands are reviewed every April.", {"tenant": "acme", "dept": "hr", "acl": ["hr"]}),
    ("d4#0", "Globex refunds take 14 days.", {"tenant": "globex", "dept": "sales", "acl": ["all"]}),
    ("d5#0", "The X2 robot lifts 300 kg in the warehouse.", {"tenant": "globex", "dept": "eng", "acl": ["eng"]}),
]

BACKENDS = [("memory", None), ("faiss", "faiss"), ("chroma", "chromadb"), ("qdrant", "qdrant_client")]


def chunks():
    return [make_chunk(cid, text, index=int(cid.split("#")[1]), **meta) for cid, text, meta in ROWS]


def make_store(name, path):
    for kw in ({"path": str(path), "dim": DIM}, {"path": str(path)}, {"dim": DIM}, {}):
        try:
            return get_store(name, **kw)
        except TypeError:
            continue
    raise AssertionError(f"get_store({name!r}) accepts none of path/dim")


class StoreContract:
    """Mixin; subclasses set ``backend``."""
    backend = "memory"

    def setUp(self):
        super().setUp()
        self.store = make_store(self.backend, self.tmp / "store")
        self.addCleanup(self._close)
        self.cs = chunks()
        self.vecs = EMB.embed([c.text for c in self.cs])
        self.store.upsert(self.cs, self.vecs, namespace="a")

    def _close(self):
        close = getattr(self.store, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def q(self, text, **kw):
        return self.store.search(EMB.embed_query(text), **kw)

    def test_is_vector_store(self):
        self.assertIsInstance(self.store, VectorStore)

    def test_count_and_search_self(self):
        self.assertEqual(self.store.count("a"), len(ROWS))
        for c, v in zip(self.cs, self.vecs):
            hits = self.store.search(v, k=3, namespace="a")
            self.assertEqual(hit_id(hits[0]), c.id)
            self.assertEqual(hits[0].chunk.text, c.text)
            self.assertEqual(hits[0].chunk.metadata.get("tenant"), c.metadata["tenant"])
            scores = [h.score for h in hits]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_k_limits(self):
        self.assertEqual(len(self.q("refund", k=2, namespace="a")), 2)
        self.assertEqual(len(self.q("refund", k=50, namespace="a")), len(ROWS))

    def test_filter_equality(self):
        hits = self.q("refunds", k=10, filter={"tenant": "globex"}, namespace="a")
        self.assertEqual({hit_id(h) for h in hits}, {"d4#0", "d5#0"})

    def test_filter_any_of(self):
        hits = self.q("policy", k=10, filter={"dept": ["hr", "it"]}, namespace="a")
        self.assertEqual({hit_id(h) for h in hits}, {"d2#0", "d3#0"})

    def test_filter_combined(self):
        hits = self.q("refunds", k=10, filter={"tenant": "acme", "dept": "sales"}, namespace="a")
        self.assertEqual({hit_id(h) for h in hits}, {"d1#0", "d1#1"})

    def test_namespace_isolation(self):
        other = make_chunk("z#0", "Refunds are accepted within 30 days of purchase.", tenant="acme")
        self.store.upsert([other], EMB.embed([other.text]), namespace="b")
        self.assertEqual(self.store.count("b"), 1)
        self.assertEqual(self.store.count("a"), len(ROWS))
        self.assertEqual([hit_id(h) for h in self.q("refunds", k=10, namespace="b")], ["z#0"])
        self.assertNotIn("z#0", {hit_id(h) for h in self.q("refunds", k=10, namespace="a")})
        self.store.delete(["z#0"], namespace="a")  # deleting in a must not touch b
        self.assertEqual(self.store.count("b"), 1)
        self.assertEqual(self.q("anything", k=5, namespace="empty-ns"), [])

    def test_upsert_replaces(self):
        new = make_chunk("d1#0", "Refunds now accepted within 60 days.", tenant="acme", dept="sales")
        self.store.upsert([new], EMB.embed([new.text]), namespace="a")
        self.assertEqual(self.store.count("a"), len(ROWS))
        top = self.q("Refunds now accepted within 60 days.", k=1, namespace="a")[0]
        self.assertEqual(hit_id(top), "d1#0")
        self.assertIn("60 days", top.chunk.text)

    def test_delete_and_delete_where(self):
        self.store.delete(["d1#0", "d1#1"], namespace="a")
        self.assertEqual(self.store.count("a"), len(ROWS) - 2)
        self.assertNotIn("d1#0", {hit_id(h) for h in self.q("refunds", k=10, namespace="a")})
        self.store.delete_where({"tenant": "globex"}, namespace="a")
        self.assertEqual(self.store.count("a"), 2)
        self.assertEqual({hit_id(h) for h in self.q("x", k=10, namespace="a")}, {"d2#0", "d3#0"})

    def test_dimension_mismatch_rejected(self):
        c = make_chunk("bad#0", "bad")
        with self.assertRaises(Exception):
            self.store.upsert([c], [[0.1] * (DIM + 3)], namespace="a")
            self.store.upsert([c, c], [[0.1] * DIM], namespace="a")  # length mismatch

    def test_save_and_load(self):
        snap = self.tmp / "snapshot"
        self.store.save(str(snap))
        self._close()
        before = [hit_id(h) for h in self.q("refunds within 30 days", k=3, namespace="a")] \
            if self.backend == "memory" else None
        self.store = None
        gc.collect()
        fresh = make_store(self.backend, self.tmp / "store2")
        loaded = fresh.load(str(snap))
        st = loaded if isinstance(loaded, VectorStore) else fresh
        self.store = st
        self.assertEqual(st.count("a"), len(ROWS))
        hits = st.search(EMB.embed_query("refunds within 30 days"), k=3, namespace="a")
        self.assertEqual(hit_id(hits[0]), "d1#0")
        if before:
            self.assertEqual([hit_id(h) for h in hits], before)


class MemoryStoreTest(StoreContract, TempDirTestCase):
    backend = "memory"

    def test_acl_list_intersection(self):
        # chunk acl is a list; filter list = "any of" -> intersection semantics
        hits = self.q("policy", k=10, filter={"acl": ["hr", "all"]}, namespace="a")
        self.assertEqual({hit_id(h) for h in hits}, {"d1#0", "d1#1", "d3#0", "d4#0"})

    def test_ops_backup_restore_benchmark(self):
        from ragkit.vectorstores.ops import backup, benchmark, restore
        p = self.tmp / "backup.json"
        backup(self.store, str(p))
        self.assertTrue(p.exists() or any(self.tmp.glob("backup*")))
        r = restore(str(p))
        self.assertEqual(r.count("a"), len(ROWS))
        res = benchmark(make_store("memory", self.tmp / "b"), n=200, dim=16, k=5, queries=10)
        self.assertIsInstance(res, dict)
        self.assertTrue(any("recall" in k for k in res), res)


@unittest.skipUnless(has("faiss"), "faiss-cpu not installed")
class FaissStoreTest(StoreContract, TempDirTestCase):
    backend = "faiss"


@unittest.skipUnless(has("chromadb"), "chromadb not installed")
class ChromaStoreTest(StoreContract, TempDirTestCase):
    backend = "chroma"


@unittest.skipUnless(has("qdrant_client"), "qdrant-client not installed")
class QdrantStoreTest(StoreContract, TempDirTestCase):
    backend = "qdrant"


class FactoryTests(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaises(bad_input_errors()):
            get_store("no-such-backend")


if __name__ == "__main__":
    unittest.main()
