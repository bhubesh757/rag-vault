"""MockLLM, prompt rendering and the end-to-end RAGPipeline in mock mode."""
import json
import re
import unittest

from tests.unit._helpers import (bad_input_errors, FACTS_CORPUS, SAMPLE_CORPUS, TempDirTestCase, attr, source_of,
                                 write_corpus)

from ragkit.llm.base import LLM, MockLLM
from ragkit.models import Answer, Document
from ragkit.pipeline import RAGPipeline
from ragkit.prompts import RAG_ANSWER_PROMPT, render

IDK = "I don't know based on the provided documents."


def rag_prompt(context, question):
    names = set(re.findall(r"\{\{\s*(\w+)\s*\}\}", RAG_ANSWER_PROMPT)) or \
        set(re.findall(r"(?<!\{)\{(\w+)\}(?!\})", RAG_ANSWER_PROMPT))
    vars_ = {}
    for n in names:
        if "context" in n or "passage" in n or "document" in n:
            vars_[n] = context
        elif "question" in n or "query" in n:
            vars_[n] = question
        else:
            vars_[n] = ""
    return render(RAG_ANSWER_PROMPT, **vars_)


CTX = ("[pol#0] Northwind accepts refunds within 30 days of purchase.\n"
       "[pol#1] Custom robots are not refundable.\n"
       "[sec#0] Laptops must use full disk encryption.")


class PromptTests(unittest.TestCase):
    def test_render_substitutes(self):
        out = render("Hello {{name}}, ask: {{question}}", name="Ana", question="why?")
        self.assertEqual(out, "Hello Ana, ask: why?")

    def test_render_missing_variable(self):
        with self.assertRaises(bad_input_errors()):
            render("Hello {{name}}")

    def test_rag_prompt_mentions_citations(self):
        p = rag_prompt(CTX, "What is the refund window?")
        self.assertIn("[pol#0]", p)
        self.assertIn("What is the refund window?", p)
        self.assertNotIn("{{", p)


class MockLLMTests(unittest.TestCase):
    def test_extractive_answer_with_citation(self):
        llm = MockLLM()
        self.assertIsInstance(llm, LLM)
        r = llm.complete(rag_prompt(CTX, "How many days is the refund window?"))
        self.assertIn("30 days", r.text)
        self.assertIn("[pol#0]", r.text)
        self.assertNotIn("[sec#0]", r.text)
        self.assertGreater(r.input_tokens, 0)
        self.assertGreater(r.output_tokens, 0)

    def test_deterministic(self):
        p = rag_prompt(CTX, "Are custom robots refundable?")
        self.assertEqual(MockLLM().complete(p).text, MockLLM().complete(p).text)

    def test_i_dont_know(self):
        r = MockLLM().complete(rag_prompt(CTX, "What is the capital city of Peru?"))
        self.assertIn(IDK, r.text)
        self.assertNotRegex(r.text, r"\[\w+#\d+\]")

    def test_stream_matches_complete(self):
        p = rag_prompt(CTX, "How many days is the refund window?")
        parts = list(MockLLM().stream(p))
        self.assertGreater(len(parts), 1, "stream should yield more than one piece")
        joined = "".join(p if isinstance(p, str) else attr(p, "text", "delta") for p in parts)
        self.assertEqual(joined.strip(), MockLLM().complete(p).text.strip())


class PipelineTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.corpus = write_corpus(self.tmp / "docs")
        self.p = RAGPipeline.mock()
        self.report = self.p.ingest([str(self.corpus)])

    def test_ingest_report(self):
        docs = attr(self.report, "documents", "docs", "num_documents", "n_documents")
        chunks = attr(self.report, "chunks", "num_chunks", "n_chunks")
        self.assertEqual(docs if isinstance(docs, int) else len(docs), len(FACTS_CORPUS))
        self.assertGreaterEqual(chunks if isinstance(chunks, int) else len(chunks), len(FACTS_CORPUS))

    def test_query_cites_the_right_source(self):
        a = self.p.query("How many days do customers have to request a refund?")
        self.assertIsInstance(a, Answer)
        self.assertIn("30 days", a.answer)
        self.assertTrue(a.citations, "answer has no citations")
        hit_ids = {h.chunk.id for h in a.hits}
        for c in a.citations:
            self.assertIn(c.chunk_id, hit_ids, "citation does not point at a retrieved chunk")
            self.assertTrue(c.source.endswith("refunds.md"), c.source)
            self.assertIn(f"[{c.chunk_id}]", a.answer)
        self.assertGreaterEqual(a.latency_ms, 0)

    def test_unanswerable(self):
        a = self.p.query("What is the boiling point of mercury on Venus?")
        self.assertIn(IDK, a.answer)
        self.assertEqual(a.citations, [])

    def test_retrieve(self):
        hits = self.p.retrieve("disk encryption", k=2)
        self.assertLessEqual(len(hits), 2)
        self.assertIn("encryption", hits[0].chunk.text)

    def test_stream(self):
        parts = list(self.p.stream("How many days do customers have to request a refund?"))
        self.assertTrue(parts)
        text = "".join(p for p in parts if isinstance(p, str))
        self.assertIn("30", text)

    def test_reingest_is_idempotent(self):
        before = self.p.retrieve("refund", k=50)
        self.p.ingest([str(self.corpus)])
        after = self.p.retrieve("refund", k=50)
        self.assertEqual(len({h.chunk.id for h in after}), len(after))
        self.assertEqual(len(after), len(before), "re-ingest duplicated chunks")

    def test_tenant_filter_in_pipeline(self):
        p = RAGPipeline.mock()
        p.ingest([Document(id="ta", text="Acme bonus is 10 percent.", source="acme.md")], tenant="acme")
        p.ingest([Document(id="tb", text="Globex bonus is 99 percent.", source="globex.md")], tenant="globex")
        a = p.query("What is the bonus percent?", filter={"tenant": "acme"})
        self.assertIn("10 percent", a.answer)
        self.assertNotIn("99", a.answer)
        self.assertTrue(all(h.chunk.metadata.get("tenant") == "acme" for h in a.hits))

    def test_user_groups_acl(self):
        p = RAGPipeline.mock()
        p.ingest([Document(id="hr", text="Salary bands are reviewed in April.", source="hr.md",
                           metadata={"acl": ["hr"]}),
                  Document(id="pub", text="The office opens at 9 am.", source="pub.md",
                           metadata={"acl": ["all"]})])
        a = p.query("When are salary bands reviewed?", user_groups=["eng", "all"])
        self.assertNotIn("April", a.answer)
        self.assertTrue(all("hr" not in (h.chunk.metadata.get("acl") or []) for h in a.hits))
        b = p.query("When are salary bands reviewed?", user_groups=["hr"])
        self.assertIn("April", b.answer)


@unittest.skipUnless(SAMPLE_CORPUS.exists(), "shared/sample_corpus missing")
class SampleCorpusE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = RAGPipeline.mock()
        cls.p.ingest([str(SAMPLE_CORPUS)])
        cls.cases = [json.loads(l) for l in (SAMPLE_CORPUS / "eval.jsonl").read_text().splitlines() if l.strip()]

    def test_eval_file_shape(self):
        self.assertGreaterEqual(len(self.cases), 5)
        for c in self.cases:
            self.assertIn("question", c)
            self.assertIn("ground_truth", c)
            self.assertIn("gold_chunk_sources", c)

    def test_cited_answers_from_gold_sources(self):
        good = 0
        for c in self.cases:
            a = self.p.query(c["question"])
            gold = {s.split("/")[-1] for s in c["gold_chunk_sources"]}
            cited = {cit.source.replace("\\", "/").split("/")[-1] for cit in a.citations}
            if cited & gold:
                good += 1
        self.assertGreaterEqual(good / len(self.cases), 0.6,
                                f"only {good}/{len(self.cases)} answers cite a gold source")

    def test_refund_question(self):
        refund = [c for c in self.cases if "refund" in c["question"].lower()]
        if not refund:
            self.skipTest("no refund question in eval.jsonl")
        a = self.p.query(refund[0]["question"])
        self.assertTrue(a.citations)
        self.assertNotIn(IDK, a.answer)


if __name__ == "__main__":
    unittest.main()
