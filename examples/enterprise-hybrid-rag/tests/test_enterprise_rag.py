"""Tests for the enterprise hybrid RAG example (mock mode, no network)."""
import os
import secrets
import sys
import unittest
from pathlib import Path

os.environ.setdefault("RAGKIT_OFFLINE", "1")  # mock tests never download tiktoken encodings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enterprise_rag import build_service, create_app  # noqa: E402

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


class EnterpriseRAGTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = build_service(mock=True)
        cls.hr_key = secrets.token_urlsafe(12)
        cls.eng_key = secrets.token_urlsafe(12)
        cls.keys = {cls.hr_key: {"tenant": "northwind", "groups": ["hr"]},
                    cls.eng_key: {"tenant": "northwind", "groups": ["engineering"]}}

    def test_all_sources_ingested(self):
        self.assertGreaterEqual(self.svc.rag.store.count(), 6)

    def test_acl_blocks_hr_docs(self):
        ans = self.svc.ask("What is the annual bonus target?", groups=["engineering"], tenant="northwind")
        self.assertFalse(any(h.chunk.id.startswith("compensation") for h in ans.hits))
        self.assertNotIn("10%", ans.answer)

    def test_acl_allows_hr(self):
        ans = self.svc.ask("What is the annual bonus target?", groups=["hr"], tenant="northwind")
        self.assertIn("10%", ans.answer)
        self.assertTrue(ans.citations)

    def test_metadata_filter(self):
        ans = self.svc.ask("Orion AMR", groups=["sales", "support", "engineering"], tenant="northwind",
                           filters={"department": "sales"})
        self.assertTrue(ans.hits)
        self.assertTrue(all(h.chunk.metadata.get("department") == "sales" for h in ans.hits))

    def test_other_tenant_sees_nothing(self):
        ans = self.svc.ask("What is the annual bonus target?", groups=["hr"], tenant="globex")
        self.assertFalse(ans.hits)

    @unittest.skipIf(TestClient is None, "fastapi not installed")
    def test_api_auth(self):
        c = TestClient(create_app(self.svc, api_keys=self.keys))
        self.assertEqual(c.get("/health").status_code, 200)
        self.assertEqual(c.post("/v1/query", json={"question": "x"}).status_code, 401)
        self.assertEqual(c.post("/v1/query", json={"question": "x"}, headers={"X-API-Key": "nope"}).status_code, 401)
        r = c.post("/v1/query", json={"question": "x", "filters": {"acl": "hr"}},
                   headers={"X-API-Key": self.eng_key})
        self.assertEqual(r.status_code, 400)
        r = c.post("/v1/query", json={"question": "What does error E-104 mean?"},
                   headers={"X-API-Key": self.eng_key})
        self.assertEqual(r.status_code, 200)
        self.assertIn("lidar", r.json()["answer"].lower())

    @unittest.skipIf(TestClient is None, "fastapi not installed")
    def test_sources_endpoint_respects_groups(self):
        c = TestClient(create_app(self.svc, api_keys=self.keys))
        depts = {s["department"] for s in c.get("/v1/sources", headers={"X-API-Key": self.eng_key}).json()["sources"]}
        self.assertNotIn("sales", depts)
        self.assertIn("engineering", depts)


if __name__ == "__main__":
    unittest.main()
