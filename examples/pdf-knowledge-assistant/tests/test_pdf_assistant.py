"""Unit tests for the PDF knowledge assistant example (mock mode, no network)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RAGKIT_OFFLINE", "1")  # mock tests never download tiktoken encodings

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from pdf_assistant import PdfAssistant, minimal_pdf, write_sample_pdf  # noqa: E402


def has(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


class MinimalPdf(unittest.TestCase):
    def test_header_and_trailer(self):
        data = minimal_pdf([["Hello (world)"], ["Second page"]])
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        self.assertIn(b"/Count 2", data)
        self.assertTrue(data.rstrip().endswith(b"%%EOF"))

    @unittest.skipUnless(has("pypdf"), "pypdf not installed")
    def test_text_is_extractable(self):
        import pypdf
        with tempfile.TemporaryDirectory() as d:
            p = write_sample_pdf(Path(d) / "s.pdf", [["Alpha line one"], ["Beta (paren) line"]])
            reader = pypdf.PdfReader(str(p))
            self.assertEqual(len(reader.pages), 2)
            self.assertIn("Beta (paren) line", reader.pages[1].extract_text())


@unittest.skipUnless(has("pypdf"), "pypdf not installed")
class Assistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.pdf = write_sample_pdf(Path(cls.tmp.name) / "handbook.pdf")
        cls.bot = PdfAssistant(mock=True, store="memory")
        cls.report = cls.bot.add_pdfs([cls.pdf])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ingest_counts(self):
        self.assertEqual(self.report.documents, 1)
        self.assertGreater(self.report.chunks, 0)

    def test_answer_has_page_citation(self):
        ans = self.bot.ask("How many vacation days do full-time employees receive?")
        self.assertIn("25", ans.answer)
        cites = self.bot.cite(ans)
        self.assertTrue(cites)
        self.assertIn("handbook.pdf p.2", cites[0])

    def test_unknown_question_says_i_dont_know(self):
        ans = self.bot.ask("What is the parking policy for visitors?")
        self.assertIn("don't know", ans.answer)
        self.assertEqual(ans.citations, [])

    def test_run_py_mock_exits_zero_from_other_cwd(self):
        r = subprocess.run([sys.executable, str(HERE / "run.py"), "--mock"], capture_output=True, text=True,
                           cwd=tempfile.gettempdir(), timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("all demo answers correct", r.stdout)


if __name__ == "__main__":
    unittest.main()
