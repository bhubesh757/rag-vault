"""Network providers and optional backends, without network or keys.

HTTP providers (OpenAI, Azure OpenAI, Anthropic) use urllib: urlopen is patched
and the outgoing request is checked. Backends whose client library is missing
must raise ragkit.errors.MissingDependency with a pip install line; when the
library is present they are built against a unittest.mock client.
"""
import os
import sys
import unittest
from unittest import mock

from tests.unit._helpers import bad_input_errors, UrlopenRecorder, has, make_chunk

from ragkit.errors import MissingDependency

ENV = {"OPENAI_API_KEY": "sk-test-openai", "AZURE_OPENAI_API_KEY": "az-test-key",
       "AZURE_OPENAI_ENDPOINT": "https://unit-test.openai.azure.com", "ANTHROPIC_API_KEY": "ant-test-key"}


def emb_payload(url, body):
    inputs = body.get("input", []) if isinstance(body, dict) else []
    inputs = [inputs] if isinstance(inputs, str) else inputs
    return {"data": [{"index": i, "embedding": [0.1 * (i + 1)] * 8} for i in range(len(inputs))],
            "usage": {"prompt_tokens": 3, "total_tokens": 3}}


def chat_payload(url, body):
    if "anthropic" in url or "/messages" in url:
        return {"content": [{"type": "text", "text": "Mocked answer [d#0]"}],
                "usage": {"input_tokens": 11, "output_tokens": 4}, "stop_reason": "end_turn"}
    return {"choices": [{"message": {"role": "assistant", "content": "Mocked answer [d#0]"},
                         "finish_reason": "stop", "index": 0}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}}


class EmbeddingProviders(unittest.TestCase):
    def setUp(self):
        from ragkit.embeddings import providers
        self.mod = providers
        p = mock.patch.dict(os.environ, ENV)
        p.start()
        self.addCleanup(p.stop)

    def test_openai_embedder_request(self):
        e = self.mod.OpenAIEmbedder(model="text-embedding-3-small")
        with UrlopenRecorder(emb_payload, [self.mod]) as rec:
            vecs = e.embed(["alpha", "beta"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), 8)
        call = rec.calls[0]
        self.assertIn("api.openai.com", call["url"])
        self.assertTrue(call["url"].endswith("/embeddings"))
        self.assertEqual(call["headers"].get("authorization"), "Bearer sk-test-openai")
        self.assertEqual(call["body"]["model"], "text-embedding-3-small")
        self.assertEqual(call["body"]["input"], ["alpha", "beta"])

    def test_openai_embedder_batches(self):
        e = self.mod.OpenAIEmbedder(model="text-embedding-3-small", batch_size=2)
        with UrlopenRecorder(emb_payload, [self.mod]) as rec:
            vecs = e.embed(["a", "b", "c", "d", "e"])
        self.assertEqual(len(vecs), 5)
        self.assertEqual(len(rec.calls), 3)

    def test_azure_embedder_request(self):
        e = self.mod.AzureOpenAIEmbedder(deployment="emb-deploy")
        with UrlopenRecorder(emb_payload, [self.mod]) as rec:
            e.embed(["alpha"])
        call = rec.calls[0]
        self.assertTrue(call["url"].startswith("https://unit-test.openai.azure.com"))
        self.assertIn("deployments/emb-deploy", call["url"])
        self.assertIn("api-version=", call["url"])
        self.assertEqual(call["headers"].get("api-key"), "az-test-key")

    def test_missing_key_is_clear(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            os.environ.pop("OPENAI_API_KEY")
            with self.assertRaises(Exception) as cm:
                e = self.mod.OpenAIEmbedder(model="text-embedding-3-small")
                with UrlopenRecorder(emb_payload, [self.mod]):
                    e.embed(["x"])
            self.assertIn("OPENAI_API_KEY", str(cm.exception))

    def test_sentence_transformers_missing_dependency(self):
        if has("sentence_transformers"):
            self.skipTest("sentence-transformers installed")
        with self.assertRaises(MissingDependency) as cm:
            self.mod.SentenceTransformerEmbedder("all-MiniLM-L6-v2").embed(["x"])
        self.assertIn("pip install", str(cm.exception))

    def test_huggingface_missing_dependency(self):
        if has("transformers"):
            self.skipTest("transformers installed")
        with self.assertRaises(MissingDependency) as cm:
            self.mod.HuggingFaceEmbedder("bert-base-uncased").embed(["x"])
        self.assertIn("pip install", str(cm.exception))


class ChatProviders(unittest.TestCase):
    def setUp(self):
        from ragkit.llm import providers
        self.mod = providers
        p = mock.patch.dict(os.environ, ENV)
        p.start()
        self.addCleanup(p.stop)

    def test_openai_chat(self):
        llm = self.mod.OpenAIChat(model="gpt-4o-mini")
        with UrlopenRecorder(chat_payload, [self.mod]) as rec:
            r = llm.complete("What is the refund window?", system="Be brief.", max_tokens=50)
        self.assertEqual(r.text, "Mocked answer [d#0]")
        self.assertEqual(r.input_tokens, 11)
        self.assertEqual(r.output_tokens, 4)
        call = rec.calls[0]
        self.assertTrue(call["url"].endswith("/chat/completions"))
        self.assertEqual(call["headers"].get("authorization"), "Bearer sk-test-openai")
        msgs = call["body"]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": "Be brief."})
        self.assertEqual(msgs[-1]["content"], "What is the refund window?")
        self.assertEqual(call["body"]["model"], "gpt-4o-mini")

    def test_azure_chat(self):
        llm = self.mod.AzureOpenAIChat(deployment="chat-deploy")
        with UrlopenRecorder(chat_payload, [self.mod]) as rec:
            r = llm.complete("hi")
        self.assertEqual(r.text, "Mocked answer [d#0]")
        call = rec.calls[0]
        self.assertIn("deployments/chat-deploy/chat/completions", call["url"])
        self.assertEqual(call["headers"].get("api-key"), "az-test-key")

    def test_anthropic_chat(self):
        llm = self.mod.AnthropicChat(model="claude-sonnet-4-5")
        with UrlopenRecorder(chat_payload, [self.mod]) as rec:
            r = llm.complete("Question?", system="System rules.", max_tokens=77)
        self.assertEqual(r.text, "Mocked answer [d#0]")
        self.assertEqual((r.input_tokens, r.output_tokens), (11, 4))
        call = rec.calls[0]
        self.assertEqual(call["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(call["headers"].get("x-api-key"), "ant-test-key")
        self.assertIn("anthropic-version", call["headers"])
        self.assertEqual(call["body"]["system"], "System rules.")
        self.assertEqual(call["body"]["max_tokens"], 77)
        self.assertEqual(call["body"]["messages"], [{"role": "user", "content": "Question?"}])

    def test_get_llm(self):
        from ragkit.llm.base import MockLLM
        self.assertIsInstance(self.mod.get_llm("mock"), MockLLM)
        self.assertIsInstance(self.mod.get_llm("anthropic"), self.mod.AnthropicChat)
        self.assertIsInstance(self.mod.get_llm("openai"), self.mod.OpenAIChat)
        with self.assertRaises(bad_input_errors()):
            self.mod.get_llm("no-such-llm")


def _assert_missing(test, build, pkg_hint):
    """Construct (and use) a backend whose client lib is absent -> MissingDependency."""
    with test.assertRaises(MissingDependency) as cm:
        obj = build()
        c = make_chunk("x#0", "x")
        if hasattr(obj, "upsert"):
            obj.upsert([c], [[0.0] * 8])
        elif hasattr(obj, "add_entity"):
            obj.add_entity("X")
    msg = str(cm.exception)
    test.assertIn("pip install", msg)
    test.assertIn(pkg_hint, msg)


class OptionalStores(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {"PG_DSN": "postgresql://u:p@localhost:1/db",
                                         "PINECONE_API_KEY": "pc-test", "WEAVIATE_URL": "http://localhost:1",
                                         "NEO4J_URI": "bolt://localhost:1", "NEO4J_USER": "neo4j",
                                         "NEO4J_PASSWORD": "pw"})
        p.start()
        self.addCleanup(p.stop)

    def test_errors_module(self):
        self.assertTrue(issubclass(MissingDependency, Exception))

    @unittest.skipIf(has("psycopg"), "psycopg installed")
    def test_pgvector_missing(self):
        from ragkit.vectorstores import get_store
        _assert_missing(self, lambda: get_store("pgvector", dim=8), "psycopg")

    @unittest.skipIf(has("pinecone"), "pinecone installed")
    def test_pinecone_missing(self):
        from ragkit.vectorstores import get_store
        _assert_missing(self, lambda: get_store("pinecone", dim=8), "pinecone")

    @unittest.skipIf(has("weaviate"), "weaviate-client installed")
    def test_weaviate_missing(self):
        from ragkit.vectorstores import get_store
        _assert_missing(self, lambda: get_store("weaviate", dim=8), "weaviate")

    @unittest.skipIf(has("neo4j"), "neo4j installed")
    def test_neo4j_missing(self):
        from ragkit.graph.kg import Neo4jGraph
        _assert_missing(self, lambda: Neo4jGraph(), "neo4j")

    def test_pinecone_with_mock_client(self):
        """Inject a fake `pinecone` module and check upsert/query calls."""
        fake = mock.MagicMock(name="pinecone")
        index = fake.Pinecone.return_value.Index.return_value
        index.query.return_value = {"matches": [{"id": "x#0", "score": 0.9,
                                                 "metadata": {"text": "hello", "doc_id": "x", "index": 0,
                                                              "start": 0, "end": 5, "tenant": "acme"}}]}
        with mock.patch.dict(sys.modules, {"pinecone": fake}):
            from ragkit.vectorstores import get_store
            st = get_store("pinecone", dim=8, index_name="unit")
            st.upsert([make_chunk("x#0", "hello", tenant="acme")], [[0.1] * 8], namespace="ns1")
            hits = st.search([0.1] * 8, k=3, filter={"tenant": "acme"}, namespace="ns1")
        self.assertTrue(index.upsert.called)
        kw = index.upsert.call_args.kwargs
        self.assertEqual(kw.get("namespace"), "ns1")
        self.assertTrue(index.query.called)
        qkw = index.query.call_args.kwargs
        self.assertEqual(qkw.get("namespace"), "ns1")
        self.assertEqual(qkw.get("top_k"), 3)
        self.assertIn("tenant", str(qkw.get("filter")))
        self.assertEqual(hits[0].chunk.id, "x#0")
        self.assertEqual(hits[0].chunk.text, "hello")


if __name__ == "__main__":
    unittest.main()
