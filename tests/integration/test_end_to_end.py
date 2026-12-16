"""End-to-end checks of the whole kit in mock mode (no network, no keys, temp dirs only).

    python3 -m unittest discover -s tests/integration -t .

Covers the owner's acceptance criteria end to end: document parsing and metadata,
chunk boundaries, embedding dimensions, vector indexing, retrieval accuracy
(recall@5 on shared/sample_corpus/eval.jsonl), reranking, citation generation,
API responses and tenant isolation through the API, the CLI path
(ingest -> query -> evaluate), "mock mode never opens a socket", and the
installer path (install every skill, run installed tools outside the repo).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "shared"
CORPUS = SHARED / "sample_corpus"
EVAL = CORPUS / "eval.jsonl"
SKILLS = ROOT / "skills"
PY = sys.executable
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
os.environ.setdefault("RAGKIT_LOG_LEVEL", "ERROR")
os.environ.setdefault("RAGKIT_OFFLINE", "1")

from ragkit.evaluation.benchmark import check_thresholds, load_dataset, run_eval  # noqa: E402
from ragkit.llm.base import IDK  # noqa: E402
from ragkit.models import Answer, Document  # noqa: E402
from ragkit.pipeline import RAGPipeline  # noqa: E402

RECALL_AT_5_FLOOR = 0.8  # the mock pipeline scores 1.0 today; anything below 0.8 is a regression
GOLD_CITED_FLOOR = 0.6


def has(mod: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def base(src: str) -> str:
    return str(src).replace("\\", "/").split("/")[-1]


def clean_env(**extra: str) -> dict[str, str]:
    """Environment for subprocesses: no keys, no PYTHONPATH/RAG_VAULT_HOME (installed tools must stand alone)."""
    drop = ("PYTHONPATH", "RAG_VAULT_HOME", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_ENDPOINT", "PINECONE_API_KEY", "PG_DSN", "RAG_API_KEYS")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "RAGKIT_LOG_LEVEL": "ERROR", "RAGKIT_OFFLINE": "1"})
    env.update(extra)
    return env


def run(cmd: list, cwd: Path, env: dict[str, str] | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env or clean_env(), capture_output=True,
                          text=True, timeout=timeout)


def tool(skill: str, name: str, root: Path = SKILLS) -> Path:
    return root / skill / "scripts" / name


# --------------------------------------------------------------------------- library path
@unittest.skipUnless(EVAL.exists(), "shared/sample_corpus/eval.jsonl missing")
class LibraryEndToEnd(unittest.TestCase):
    """ingest -> chunk -> embed -> index -> retrieve -> rerank -> answer -> evaluate, all in-process."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.p = RAGPipeline.mock()
        cls.report = cls.p.ingest([str(CORPUS)])
        cls.cases = load_dataset(EVAL)
        cls.files = sorted(p.name for p in CORPUS.iterdir() if p.is_file() and p.name != "eval.jsonl")

    def test_ingest_parses_every_sample_document(self):
        self.assertEqual(self.report.documents, len(self.files), self.report)
        self.assertGreaterEqual(self.report.chunks, self.report.documents)
        self.assertEqual(self.report.quarantined, [], "the clean sample corpus was quarantined")
        self.assertEqual(len(self.report.doc_ids), len(set(self.report.doc_ids)))
        chunks = self.p.store.chunks("default")
        self.assertEqual({base(c.metadata.get("source", "")) for c in chunks}, set(self.files))

    def test_chunk_metadata_and_boundaries(self):
        from ragkit.ingestion import load_path
        docs = {d.id: d for d in load_path(str(CORPUS))}
        chunks = self.p.store.chunks("default")
        self.assertEqual(len({c.id for c in chunks}), len(chunks), "duplicate chunk ids in the index")
        for c in chunks:
            with self.subTest(chunk=c.id):
                self.assertTrue(c.text.strip())
                self.assertTrue(c.id.startswith(f"{c.doc_id}#"), c.id)
                for key in ("source", "format"):
                    self.assertIn(key, c.metadata, f"chunk {c.id} lacks metadata '{key}'")
                self.assertTrue(Path(c.metadata["source"]).exists(), c.metadata["source"])
                self.assertLessEqual(0, c.start)
                self.assertLessEqual(c.start, c.end)
                d = docs.get(c.doc_id)
                if d is not None and not c.metadata.get("is_parent") and c.metadata.get("content") != "table":
                    self.assertLessEqual(c.end, len(d.text))
                    self.assertEqual(d.text[c.start:c.end].strip(), c.text.strip(),
                                     "chunk text does not match its [start:end] span in the document")

    def test_metadata_extraction_on_sample_corpus(self):
        from ragkit.ingestion import load_path
        from ragkit.ingestion.metadata import extract_metadata
        for d in load_path(str(CORPUS)):
            with self.subTest(source=base(d.source)):
                md = extract_metadata(d)
                self.assertEqual(len(md["sha256"]), 64)
                self.assertTrue(md.get("title"))
                self.assertTrue(md.get("format"))
                self.assertGreater(md.get("word_count", md.get("words", 1)), 0)

    def test_embedding_dimensions_and_index_size(self):
        chunks = self.p.store.chunks("default")
        self.assertEqual(self.p.store.count("default"), len(chunks))
        dim = self.p.embedder.dim
        self.assertGreater(dim, 0)
        vecs = self.p.embedder.embed([c.text for c in chunks[:5]])
        self.assertEqual({len(v) for v in vecs}, {dim})
        self.assertEqual(len(self.p.embedder.embed_query("restocking fee")), dim)

    def test_recall_at_5_on_eval_set(self):
        found = 0
        for c in self.cases:
            hits = self.p.retrieve(c["question"], k=5)
            self.assertLessEqual(len(hits), 5)
            gold = {base(s) for s in c["gold_chunk_sources"]}
            if {base(h.chunk.metadata.get("source", "")) for h in hits} & gold:
                found += 1
        recall = found / len(self.cases)
        self.assertGreaterEqual(recall, RECALL_AT_5_FLOOR, f"recall@5 {recall:.2f} below {RECALL_AT_5_FLOOR}")

    def test_reranking_orders_by_relevance(self):
        from ragkit.retrieval.rerank import LexicalReranker
        q = "What restocking fee applies to opened hardware?"
        first = self.p.retrieve(q, k=10)
        self.assertTrue(first)
        out = LexicalReranker().rerank(q, list(reversed(first)), top_k=3)
        self.assertLessEqual(len(out), 3)
        scores = [h.score for h in out]
        self.assertEqual(scores, sorted(scores, reverse=True), "reranked hits are not sorted by score")
        self.assertEqual(base(out[0].chunk.metadata["source"]), "refund_policy.md")
        self.assertIn("restocking", out[0].chunk.text.lower())

    def test_every_citation_points_at_a_retrieved_hit(self):
        cited_gold = 0
        for c in self.cases:
            with self.subTest(q=c["question"]):
                a = self.p.query(c["question"])
                self.assertIsInstance(a, Answer)
                hit_ids = {h.chunk.id for h in a.hits}
                for cit in a.citations:
                    self.assertIn(cit.chunk_id, hit_ids, "citation to a chunk that was not retrieved")
                    self.assertIn(f"[{cit.chunk_id}]", a.answer, "citation missing from the answer text")
                    self.assertTrue(Path(cit.source).exists(), cit.source)
                if IDK not in a.answer:
                    self.assertTrue(a.citations, f"answer without citations: {a.answer!r}")
                if {base(x.source) for x in a.citations} & {base(s) for s in c["gold_chunk_sources"]}:
                    cited_gold += 1
        self.assertGreaterEqual(cited_gold / len(self.cases), GOLD_CITED_FLOOR)

    def test_unanswerable_question_says_so(self):
        a = self.p.query("What is the boiling point of mercury on Venus?")
        self.assertIn(IDK, a.answer)
        self.assertEqual(a.citations, [])

    def test_evaluate_and_gate(self):
        rep = run_eval(self.p, self.cases, k=5)
        self.assertEqual(rep.n, len(self.cases))
        self.assertGreaterEqual(rep.metrics["recall@5"], RECALL_AT_5_FLOOR)
        self.assertGreaterEqual(rep.metrics["hit_rate@5"], RECALL_AT_5_FLOOR)
        self.assertEqual(rep.metrics.get("error_rate", 0.0), 0.0)
        for key in ("p50_ms", "p95_ms"):
            self.assertIn(key, rep.latency)
        thresholds = SKILLS / "rag-evaluation-benchmarking" / "data" / "thresholds.json"
        if thresholds.exists():
            gate = check_thresholds(rep, json.loads(thresholds.read_text(encoding="utf-8")))
            self.assertTrue(gate.passed, gate)
        self.assertFalse(check_thresholds(rep, {"recall@5": 1.01}).passed)

    def test_save_and_reload_gives_the_same_answer(self):
        q = self.cases[0]["question"]
        tmp = Path(tempfile.mkdtemp(prefix="ragvault-it-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.p.save(tmp / "idx.json")
        p2 = RAGPipeline.mock().load(tmp / "idx.json")
        self.assertEqual(p2.query(q).answer, self.p.query(q).answer)


# --------------------------------------------------------------------------- API path
@unittest.skipUnless(has("fastapi") and has("httpx"), "fastapi/httpx not installed")
class ApiEndToEnd(unittest.TestCase):
    """The HTTP API over the sample corpus: response shape, auth, and tenant isolation."""

    KEYS = {"key-northwind": {"tenant": "northwind", "groups": ["all"]},
            "key-rival": {"tenant": "rival", "groups": ["all"]}}
    SECRET = "Rival Corp's launch codename is BLUEHERON and its refund window is 90 days."

    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        from ragkit.serving.api import create_app
        cls.p = RAGPipeline.mock()
        cls.p.ingest([str(CORPUS)], tenant="northwind")
        cls.p.ingest([Document(id="rival-secret", text=cls.SECRET, source="rival_secret.md")], tenant="rival")
        cls.client = TestClient(create_app(pipeline=cls.p, api_keys=cls.KEYS))

    def ask(self, key: str, question: str, **extra) -> dict:
        r = self.client.post("/v1/query", json={"question": question, **extra}, headers={"X-API-Key": key})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_query_response_shape_and_citations(self):
        body = self.ask("key-northwind", "How long do customers have to return unopened hardware?")
        for key in ("answer", "citations", "chunks", "usage", "latency_ms"):
            self.assertIn(key, body)
        self.assertIn("30 days", body["answer"])
        chunk_ids = {c["id"] for c in body["chunks"]}
        self.assertTrue(body["citations"])
        for cit in body["citations"]:
            self.assertIn(cit["chunk_id"], chunk_ids)
            self.assertEqual(base(cit["source"]), "refund_policy.md")

    def test_cross_tenant_query_returns_nothing_from_the_other_tenant(self):
        for extra in ({}, {"filter": {"tenant": "rival"}}, {"filter": {"doc_id": "rival-secret"}}):
            with self.subTest(extra=extra):
                body = self.ask("key-northwind", "What is Rival Corp's launch codename?", **extra)
                flat = json.dumps(body)
                self.assertNotIn("BLUEHERON", flat)
                self.assertNotIn("rival_secret", flat)
                self.assertNotIn("90 days", flat)
        body = self.ask("key-rival", "How long do customers have to return unopened hardware?")
        self.assertFalse({base(c["source"]) for c in body["chunks"]} & {p.name for p in CORPUS.iterdir()},
                         "the rival tenant can see northwind documents")
        self.assertNotIn("30 days", body["answer"])
        own = self.ask("key-rival", "What is the launch codename?")
        self.assertIn("BLUEHERON", own["answer"])

    def test_api_ingest_is_tenant_scoped(self):
        h = {"X-API-Key": "key-rival"}
        r = self.client.post("/v1/ingest", headers=h, json={"documents": [
            {"id": "parking", "text": "Rival staff park for free in lot Q7 on Sundays.", "source": "parking.md"}]})
        self.assertEqual(r.status_code, 202, r.text)
        job = r.json()["job_id"]
        for _ in range(100):
            status = self.client.get(f"/v1/jobs/{job}", headers=h).json().get("status")
            if status in ("done", "completed", "succeeded", "failed", "error"):
                break
            time.sleep(0.05)
        self.assertIn(status, ("done", "completed", "succeeded"))
        self.assertEqual(self.client.get(f"/v1/jobs/{job}", headers={"X-API-Key": "key-northwind"}).status_code, 404)
        self.assertIn("Q7", self.ask("key-rival", "Where do staff park on Sundays?")["answer"])
        self.assertNotIn("Q7", json.dumps(self.ask("key-northwind", "Where do staff park on Sundays?")))

    def test_auth_required(self):
        r = self.client.post("/v1/query", json={"question": "refund?"})
        self.assertIn(r.status_code, (401, 403))


# --------------------------------------------------------------------------- CLI path
class CliEndToEnd(unittest.TestCase):
    """The documented command-line path: ingest -> query -> evaluate, in a temp folder."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ragvault-it-cli-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_ingest_query_evaluate(self):
        ing = tool("rag-document-ingestion", "ingest_pipeline.py")
        first = run([PY, ing, CORPUS, "--manifest", "m.json", "--store-path", "idx.json"], self.tmp)
        self.assertEqual(first.returncode, 0, first.stderr[-1500:])
        self.assertTrue((self.tmp / "m.json").exists() and (self.tmp / "idx.json").exists())
        again = run([PY, ing, CORPUS, "--manifest", "m.json", "--store-path", "idx.json"], self.tmp)
        self.assertEqual(again.returncode, 0, again.stderr[-1500:])
        self.assertIn("unchanged", again.stdout)

        q = run([PY, tool("rag-production-engineering", "rag_pipeline.py"), "--docs", CORPUS,
                 "What restocking fee applies to opened hardware?", "--mock", "--json"], self.tmp)
        self.assertEqual(q.returncode, 0, q.stderr[-1500:])
        ans = json.loads(q.stdout)
        self.assertIn("15%", ans["answer"])
        hit_ids = {h["id"] for h in ans["hits"]}
        self.assertTrue(ans["citations"])
        self.assertTrue({c["chunk_id"] for c in ans["citations"]} <= hit_ids)

        thresholds = SKILLS / "rag-evaluation-benchmarking" / "data" / "thresholds.json"
        ev = run([PY, tool("rag-evaluation-benchmarking", "rag_evaluator.py"), "--docs", CORPUS, "--dataset", EVAL,
                  "--mock", "--thresholds", thresholds, "--out", "report.json"], self.tmp)
        self.assertEqual(ev.returncode, 0, ev.stdout[-1500:] + ev.stderr[-1500:])
        rep = json.loads((self.tmp / "report.json").read_text(encoding="utf-8"))
        metrics = rep.get("metrics", rep.get("report", {}).get("metrics", {}))
        self.assertGreaterEqual(metrics["recall@5"], RECALL_AT_5_FLOOR)

    def test_mock_cli_never_opens_a_socket(self):
        """Run --mock CLIs in-process with socket connects trapped and no offline env vars set."""
        probe = textwrap.dedent("""
            import json, runpy, socket, sys
            attempts = []
            def trap(*a, **k):
                attempts.append(repr(a[1:] if len(a) > 1 else a)[:120])
                raise OSError("network disabled by test")
            socket.socket.connect = trap
            socket.socket.connect_ex = trap
            socket.create_connection = trap
            script, *argv = sys.argv[1:]
            sys.argv = [script, *argv]
            sys.path.insert(0, __import__("os").path.dirname(script))  # as "python3 script.py" would
            code = 0
            try:
                runpy.run_path(script, run_name="__main__")
            except SystemExit as e:
                code = e.code or 0
            print("\\n@@" + json.dumps({"code": code, "attempts": attempts}))
        """)
        env = clean_env()
        for k in ("RAGKIT_OFFLINE", "MOCK_LLM", "RAGKIT_TOKENIZER"):
            env.pop(k, None)
        cmds = [
            [tool("rag-production-engineering", "rag_pipeline.py"), "--docs", CORPUS,
             "How long do customers have to return unopened hardware?", "--mock"],
            [tool("rag-retrieval-optimization", "reranker.py"), "--docs", CORPUS, "refund window",
             "--reranker", "llm", "--mock"],
            [tool("rag-agentic-workflows", "agentic_rag.py"), "--docs", CORPUS, "refund window", "--mock"],
            [tool("rag-evaluation-benchmarking", "rag_evaluator.py"), "--docs", CORPUS, "--dataset", EVAL, "--mock"],
        ]
        for cmd in cmds:
            with self.subTest(tool=Path(cmd[0]).name):
                if not Path(cmd[0]).exists():
                    self.skipTest(f"{cmd[0]} missing")
                r = run([PY, "-c", probe, *cmd], self.tmp, env=env)
                tail = r.stdout.rsplit("@@", 1)
                self.assertEqual(len(tail), 2, r.stdout[-800:] + r.stderr[-1500:])
                res = json.loads(tail[1])
                self.assertEqual(res["code"], 0, r.stderr[-1500:])
                self.assertEqual(res["attempts"], [], "mock mode tried to open a network connection")

    def test_tokens_skip_tiktoken_offline(self):
        """RAGKIT_OFFLINE / MOCK_LLM / RAGKIT_TOKENIZER=estimate must not load (download) an encoding."""
        probe = textwrap.dedent("""
            import sys, types
            calls = []
            fake = types.ModuleType("tiktoken")
            def boom(name):
                calls.append(name)
                raise RuntimeError("download attempted")
            fake.get_encoding = fake.encoding_for_model = boom
            fake.list_encoding_names = lambda: ["cl100k_base"]
            fake.encoding_name_for_model = lambda m: "cl100k_base"
            sys.modules["tiktoken"] = fake
            sys.path.insert(0, sys.argv[1])
            from ragkit.tokens import backend, count_tokens
            assert count_tokens("hello offline world") > 0
            print(backend(), len(calls))
        """)
        for var, val in (("RAGKIT_OFFLINE", "1"), ("MOCK_LLM", "1"), ("RAGKIT_TOKENIZER", "estimate")):
            with self.subTest(var=var):
                env = clean_env()
                for k in ("RAGKIT_OFFLINE", "MOCK_LLM", "RAGKIT_TOKENIZER"):
                    env.pop(k, None)
                env[var] = val
                env["TIKTOKEN_CACHE_DIR"] = str(self.tmp / "empty-cache")
                r = run([PY, "-c", probe, SHARED], self.tmp, env=env)
                self.assertEqual(r.returncode, 0, r.stderr[-1500:])
                self.assertEqual(r.stdout.split(), ["estimate", "0"])


# --------------------------------------------------------------------------- installer path
@unittest.skipUnless((ROOT / "install_skills.py").exists(), "install_skills.py missing")
class InstallerEndToEnd(unittest.TestCase):
    """Install every skill to a temp dir, then run three installed tools with no access to the repo."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="ragvault-it-install-"))
        cls.dest = cls.tmp / "skills"
        cls.work = cls.tmp / "work"
        shutil.copytree(CORPUS, cls.work / "corpus")
        cls.result = run([PY, ROOT / "install_skills.py", "install", "all", "--dest", cls.dest], cls.tmp)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self) -> None:
        self.assertEqual(self.result.returncode, 0, self.result.stdout[-800:] + self.result.stderr[-1500:])

    def installed(self, skill: str, name: str) -> Path:
        p = tool(skill, name, root=self.dest)
        self.assertTrue(p.exists(), f"{p} not installed")
        return p

    def test_every_skill_installed(self):
        want = {d.name for d in SKILLS.iterdir() if (d / "SKILL.md").exists()}
        got = {d.name for d in self.dest.iterdir() if (d / "SKILL.md").exists()}
        self.assertEqual(got, want)

    def test_installed_chunking_engine(self):
        r = run([PY, self.installed("rag-chunking-engineering", "chunking_engine.py"), "corpus/refund_policy.md",
                 "--strategy", "markdown", "--json"], self.work)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("#0", r.stdout)

    def test_installed_rag_pipeline(self):
        r = run([PY, self.installed("rag-production-engineering", "rag_pipeline.py"), "--docs", "corpus",
                 "How long do customers have to return unopened hardware?", "--mock"], self.work)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("30 days", r.stdout)

    def test_installed_security_scan(self):
        r = run([PY, self.installed("rag-security-engineering", "rag_security_scan.py"), "corpus", "--json"],
                self.work)
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-1500:])

    def test_installed_tools_use_their_vendored_ragkit(self):
        scripts = self.installed("rag-production-engineering", "_bootstrap.py").parent
        r = run([PY, "-c", f"import sys; sys.path.insert(0, {str(scripts)!r}); import _bootstrap, ragkit; "
                           "print(ragkit.__file__)"], self.work)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(Path(r.stdout.strip()).resolve().is_relative_to(self.dest.resolve()), r.stdout)


if __name__ == "__main__":
    unittest.main()
