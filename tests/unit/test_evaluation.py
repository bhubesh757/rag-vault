"""Retrieval metrics on hand-computed values, answer metrics, hallucinations, eval runner."""
import json
import math
import unittest

from tests.unit._helpers import FACTS_CORPUS, TempDirTestCase, attr, num, write_corpus

from ragkit.evaluation import answer_metrics as A
from ragkit.evaluation import retrieval_metrics as R

RETRIEVED = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "e", "f"}


class RetrievalMetricTests(unittest.TestCase):
    def test_recall(self):
        self.assertAlmostEqual(R.recall_at_k(RETRIEVED, RELEVANT, 3), 1 / 3)
        self.assertAlmostEqual(R.recall_at_k(RETRIEVED, RELEVANT, 5), 2 / 3)
        self.assertAlmostEqual(R.recall_at_k(RETRIEVED, {"a"}, 1), 1.0)

    def test_precision(self):
        self.assertAlmostEqual(R.precision_at_k(RETRIEVED, RELEVANT, 3), 1 / 3)
        self.assertAlmostEqual(R.precision_at_k(RETRIEVED, RELEVANT, 5), 2 / 5)
        self.assertAlmostEqual(R.precision_at_k(RETRIEVED, RELEVANT, 2), 1 / 2)

    def test_mrr(self):
        self.assertAlmostEqual(R.mrr(RETRIEVED, RELEVANT), 1 / 2)
        self.assertAlmostEqual(R.mrr(RETRIEVED, {"a"}), 1.0)
        self.assertAlmostEqual(R.mrr(RETRIEVED, {"zz"}), 0.0)

    def test_ndcg(self):
        dcg = 1 / math.log2(3) + 1 / math.log2(6)
        idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(R.ndcg_at_k(RETRIEVED, RELEVANT, 5), dcg / idcg, places=6)
        self.assertAlmostEqual(R.ndcg_at_k(["b", "e", "x"], {"b", "e"}, 3), 1.0)
        self.assertAlmostEqual(R.ndcg_at_k(["x", "y"], {"b"}, 2), 0.0)

    def test_hit_rate(self):
        self.assertEqual(R.hit_rate_at_k(RETRIEVED, RELEVANT, 1), 0.0)
        self.assertEqual(R.hit_rate_at_k(RETRIEVED, RELEVANT, 2), 1.0)

    def test_edge_cases(self):
        self.assertEqual(R.recall_at_k([], RELEVANT, 5), 0.0)
        self.assertEqual(R.precision_at_k([], RELEVANT, 5), 0.0)
        for fn in (R.recall_at_k, R.precision_at_k, R.ndcg_at_k):
            v = fn(RETRIEVED, set(), 3)  # no relevant docs: defined, finite, no ZeroDivisionError
            self.assertTrue(math.isfinite(v))

    def test_evaluate_retrieval_aggregates(self):
        cases = [{"retrieved": RETRIEVED, "relevant": list(RELEVANT)},
                 {"retrieved": ["a", "b"], "relevant": ["a"]}]
        res = R.evaluate_retrieval(cases, k=5)
        mrr = num(attr(res, "mrr", "MRR"))
        self.assertAlmostEqual(mrr, (0.5 + 1.0) / 2)


CONTEXTS = ["Northwind accepts refunds within 30 days of purchase.",
            "Refunds are paid to the original payment method within 5 business days."]


class AnswerMetricTests(unittest.TestCase):
    def test_faithfulness_orders(self):
        good = "Refunds are accepted within 30 days of purchase."
        bad = "Refunds are accepted for ten years and paid in gold coins by the CEO on Mars."
        fg, fb = num(A.faithfulness(good, CONTEXTS), "score", "faithfulness"), \
            num(A.faithfulness(bad, CONTEXTS), "score", "faithfulness")
        self.assertGreater(fg, fb)
        self.assertGreaterEqual(fg, 0.7)
        self.assertLessEqual(fb, 0.5)
        for v in (fg, fb):
            self.assertTrue(0.0 <= v <= 1.0)

    def test_answer_relevancy(self):
        q = "How long is the refund window?"
        rel = num(A.answer_relevancy(q, "The refund window is 30 days."), "score")
        irr = num(A.answer_relevancy(q, "Laptops need disk encryption."), "score")
        self.assertGreater(rel, irr)

    def test_context_recall_and_precision(self):
        gt = "Refunds are accepted within 30 days and paid to the original payment method."
        full = num(A.context_recall(gt, CONTEXTS), "score")
        none = num(A.context_recall(gt, ["The cafeteria serves lunch at noon."]), "score")
        self.assertGreater(full, none)
        try:
            cp_good = num(A.context_precision("refund window", CONTEXTS + ["Cafeteria lunch menu."]), "score")
        except TypeError:
            cp_good = num(A.context_precision("refund window", CONTEXTS + ["Cafeteria lunch menu."], gt), "score")
        self.assertTrue(0.0 <= cp_good <= 1.0)

    def test_citation_correctness(self):
        valid = {"pol#0", "pol#1", "sec#0"}
        gold = {"pol#0"}
        right = num(A.citation_correctness("Refunds within 30 days [pol#0].", valid, gold),
                    "score", "precision", "correctness")
        wrong = num(A.citation_correctness("Refunds within 30 days [sec#0] [ghost#9].", valid, gold),
                    "score", "precision", "correctness")
        none = num(A.citation_correctness("Refunds within 30 days.", valid, gold),
                   "score", "precision", "correctness")
        self.assertAlmostEqual(right, 1.0)
        self.assertLess(wrong, right)
        self.assertLess(none, right)

    def test_hallucination_flags_invented_claim(self):
        answer = ("Northwind accepts refunds within 30 days of purchase. "
                  "Zorblax Quintana founded Northwind on Mars in 1802.")
        flagged = A.detect_hallucinations(answer, CONTEXTS)
        self.assertTrue(flagged)
        joined = " ".join(map(str, flagged))
        self.assertIn("Zorblax", joined)
        self.assertNotIn("30 days", joined)
        self.assertEqual(A.detect_hallucinations("Northwind accepts refunds within 30 days of purchase.",
                                                 CONTEXTS), [])


class BenchmarkTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        from ragkit.pipeline import RAGPipeline
        self.p = RAGPipeline.mock()
        self.p.ingest([str(write_corpus(self.tmp / "docs"))])
        self.dataset = [
            {"question": "How many days do customers have to request a refund?",
             "ground_truth": "30 days", "gold_chunk_sources": ["refunds.md"]},
            {"question": "How long must passwords be?",
             "ground_truth": "at least 14 characters", "gold_chunk_sources": ["security.md"]},
        ]

    def test_run_eval_and_thresholds(self):
        from ragkit.evaluation.benchmark import check_thresholds, compare, run_eval
        rep = run_eval(self.p, self.dataset)
        d = rep.model_dump() if hasattr(rep, "model_dump") else (rep if isinstance(rep, dict) else vars(rep))
        flat = json.dumps(d, default=str)
        for key in ("recall", "mrr", "faithfulness", "p50", "p95"):
            self.assertIn(key, flat, f"report lacks {key}")
        ok = check_thresholds(rep, {})
        self.assertTrue(attr(ok, "passed", "ok", default=ok) in (True,) or ok == [] or ok is True)
        bad = check_thresholds(rep, {"faithfulness": 1.01})
        failed = attr(bad, "passed", "ok", default=None)
        self.assertTrue(failed is False or (isinstance(bad, list) and bad), bad)
        cmp = compare([rep, rep])
        self.assertTrue(cmp)


if __name__ == "__main__":
    unittest.main()
