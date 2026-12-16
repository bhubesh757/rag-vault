"""Token counting, HashEmbedder, embedding cache, dimension validation, get_embedder."""
import math
import unittest

from tests.unit._helpers import bad_input_errors, TempDirTestCase

from ragkit.embeddings import get_embedder
from ragkit.embeddings.base import Embedder, HashEmbedder
from ragkit.embeddings.cache import CachedEmbedder, validate_dims
from ragkit.tokens import count_tokens


def cos(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class TokenTests(unittest.TestCase):
    def test_basic_counts(self):
        self.assertEqual(count_tokens(""), 0)
        self.assertGreater(count_tokens("hello world"), 0)
        short, long = "robots lift boxes", "robots lift boxes " * 50
        self.assertGreater(count_tokens(long), count_tokens(short) * 20)

    def test_never_raises(self):
        for text in ["", " ", "日本語のテキスト", "🙂" * 10, "<|endoftext|>", "a" * 10000, "\x00\x01"]:
            for model in ["cl100k_base", "o200k_base", "gpt-4o", "no-such-encoding", ""]:
                with self.subTest(text=text[:10], model=model):
                    n = count_tokens(text, model=model)
                    self.assertIsInstance(n, int)
                    self.assertGreaterEqual(n, 0)

    def test_estimate_is_reasonable(self):
        # ~0.75 words per token for English; accept a wide band either way
        text = "The quick brown fox jumps over the lazy dog. " * 20
        n = count_tokens(text)
        self.assertTrue(150 <= n <= 400, n)


class CountingEmbedder(HashEmbedder):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.seen = []

    def embed(self, texts):
        self.seen.extend(texts)
        return super().embed(texts)


class HashEmbedderTests(unittest.TestCase):
    def test_dims_and_norm(self):
        e = HashEmbedder(dim=64)
        self.assertIsInstance(e, Embedder)
        self.assertEqual(e.dim, 64)
        self.assertTrue(e.name)
        self.assertTrue(str(e.version))
        vecs = e.embed(["warehouse robot", "refund policy", "x"])
        self.assertEqual(len(vecs), 3)
        for v in vecs:
            self.assertEqual(len(v), 64)
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0, places=5)
        self.assertEqual(len(HashEmbedder().embed(["a"])[0]), 256)

    def test_deterministic_across_instances(self):
        a = HashEmbedder(dim=128).embed(["The refund window is 30 days."])[0]
        b = HashEmbedder(dim=128).embed(["The refund window is 30 days."])[0]
        self.assertEqual(a, b)
        self.assertEqual(HashEmbedder(dim=128).embed_query("The refund window is 30 days."), a)

    def test_similarity_is_meaningful(self):
        e = HashEmbedder(dim=256)
        q = e.embed_query("refund window days")
        near, far = e.embed(["The refund window is 30 days.", "Laptops need disk encryption."])
        self.assertGreater(cos(q, near), cos(q, far))

    def test_empty_inputs(self):
        e = HashEmbedder(dim=32)
        self.assertEqual(e.embed([]), [])
        v = e.embed([""])[0]
        self.assertEqual(len(v), 32)
        self.assertTrue(all(math.isfinite(x) for x in v))


class CacheTests(TempDirTestCase):
    def test_cache_hit_and_persistence(self):
        path = self.tmp / "emb.db"
        inner = CountingEmbedder(dim=32)
        c = CachedEmbedder(inner, path)
        self.addCleanup(c.close)
        self.assertEqual(c.dim, 32)
        v1 = c.embed(["alpha", "beta"])
        self.assertEqual(sorted(inner.seen), ["alpha", "beta"])
        v2 = c.embed(["beta", "alpha", "gamma"])
        self.assertEqual(sorted(inner.seen), ["alpha", "beta", "gamma"], "cached texts re-embedded")
        self.assertEqual(v2[0], v1[1])
        self.assertEqual(v2[1], v1[0])
        # a new process (new instance, same file) still hits the cache
        inner2 = CountingEmbedder(dim=32)
        c2 = CachedEmbedder(inner2, path)
        self.addCleanup(c2.close)
        self.assertEqual(c2.embed(["alpha"])[0], v1[0])
        self.assertEqual(inner2.seen, [])

    def test_cache_keyed_on_version(self):
        path = self.tmp / "emb.db"
        a = CountingEmbedder(dim=32)
        ca = CachedEmbedder(a, path)
        self.addCleanup(ca.close)
        ca.embed(["alpha"])
        b = CountingEmbedder(dim=32)
        b.version = "v-other"
        cb = CachedEmbedder(b, path)
        self.addCleanup(cb.close)
        cb.embed(["alpha"])
        self.assertEqual(b.seen, ["alpha"], "a different model version must not reuse cached vectors")

    def test_validate_dims(self):
        validate_dims([[0.1] * 8, [0.2] * 8], 8)  # ok, no exception
        with self.assertRaises(bad_input_errors()) as cm:
            validate_dims([[0.1] * 8, [0.2] * 7], 8)
        self.assertIn("7", str(cm.exception))
        with self.assertRaises(bad_input_errors()):
            validate_dims([[0.1] * 4], 8)


class FactoryTests(unittest.TestCase):
    def test_mock_names(self):
        for n in ["mock", "hash"]:
            e = get_embedder(n)
            self.assertIsInstance(e, HashEmbedder)
        self.assertEqual(get_embedder("mock", dim=48).dim, 48)

    def test_unknown_name(self):
        with self.assertRaises(bad_input_errors()):
            get_embedder("definitely-not-a-provider")


if __name__ == "__main__":
    unittest.main()
