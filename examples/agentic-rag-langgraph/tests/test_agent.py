"""Tests for the agentic RAG example (mock mode, no network)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RAGKIT_OFFLINE", "1")  # mock tests never download tiktoken encodings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import build_agent, build_pipeline, choose_strategy  # noqa: E402


class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = build_pipeline(mock=True)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_router(self):
        self.assertEqual(choose_strategy("What does ERR-4012 mean?"), "keyword")
        self.assertEqual(choose_strategy("wifi password?"), "hyde")
        self.assertEqual(choose_strategy("What uptime does the Enterprise plan guarantee?"), "hybrid")

    def test_compound_question_is_decomposed(self):
        for lg in (None, False):
            out = build_agent(self.rag, use_langgraph=lg).invoke(
                {"question": "How long is the refund window and who approves refund exceptions?"}, thread_id="c")
            self.assertGreaterEqual(len(out["plan"]), 3)
            self.assertIn("30 days", out["answer"])
            self.assertTrue(out["verified"])

    def test_unanswerable_triggers_reflection_retry(self):
        out = build_agent(self.rag, max_retries=1).invoke({"question": "wifi password?"}, thread_id="u")
        self.assertEqual(out["trace"].count("reflect"), 2)
        self.assertIn("know", out["answer"])

    def test_forced_strategy(self):
        out = build_agent(self.rag, strategy="dense").invoke({"question": "What does ERR-5031 mean?"}, thread_id="d")
        self.assertEqual(set(out["strategies"].values()), {"dense"})
        with self.assertRaises(ValueError):
            build_agent(self.rag, strategy="nope")

    def test_approval_survives_new_instance(self):
        cp = str(Path(self.tmp.name) / "cp.db")
        for lg in (None, False):
            tid = f"appr-{lg}"
            first = build_agent(self.rag, checkpoint_path=cp, require_approval=True, use_langgraph=lg).invoke(
                {"question": "How long is the refund window?"}, thread_id=tid)
            self.assertEqual(first["status"], "pending_approval")
            self.assertIsNone(first["answer"])
            final = build_agent(self.rag, checkpoint_path=cp, require_approval=True, use_langgraph=lg).invoke(
                {"approved": True}, thread_id=tid)
            self.assertEqual(final["status"], "approved")
            self.assertIn("30 days", final["answer"])

    def test_rejection(self):
        cp = str(Path(self.tmp.name) / "rej.db")
        g = build_agent(self.rag, checkpoint_path=cp, require_approval=True)
        g.invoke({"question": "How long is the refund window?"}, thread_id="r")
        out = g.invoke({"approved": False}, thread_id="r")
        self.assertEqual(out["status"], "rejected")
        self.assertEqual(out["answer"], "")


if __name__ == "__main__":
    unittest.main()
