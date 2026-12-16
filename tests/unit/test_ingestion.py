"""Document loading, parsing, metadata, cleaning, dedup and the ingest manifest."""
import hashlib
import json
import unittest

from tests.unit._helpers import (TempDirTestCase, attr, doc_text, has, minimal_pdf, pick,
                                 source_of, strings_in)

from ragkit.ingestion import loaders
from ragkit.ingestion.loaders import load_path
from ragkit.models import Document


def fmt(doc):
    return str(doc.metadata.get("format", "")).lower().lstrip(".")


class LoaderTests(TempDirTestCase):
    def load_one_format(self, name, content, *, binary=False):
        p = self.tmp / name
        if binary:
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
        docs = load_path(p)
        self.assertTrue(docs, f"no documents loaded from {name}")
        for d in docs:
            self.assertIsInstance(d, Document)
            self.assertTrue(d.id)
            self.assertIn(name, d.source)
        return docs

    def test_registry_has_every_documented_format(self):
        keys = {k.lower().lstrip(".") for k in loaders.LOADERS}
        for ext in ["pdf", "docx", "csv", "xlsx", "html", "htm", "md", "txt", "json", "jsonl"]:
            self.assertIn(ext, keys)
            fn = loaders.LOADERS.get(ext, loaders.LOADERS.get("." + ext))
            self.assertTrue(callable(fn))

    def test_markdown(self):
        docs = self.load_one_format("guide.md", "# Setup Guide\n\nInstall the **robot** first.\n")
        self.assertIn("Install the", doc_text(docs))
        self.assertIn(fmt(docs[0]), {"md", "markdown"})

    def test_txt(self):
        docs = self.load_one_format("notes.txt", "Plain text notes.\nSecond line.\n")
        self.assertIn("Second line.", doc_text(docs))
        self.assertIn(fmt(docs[0]), {"txt", "text"})

    def test_html_strips_tags_scripts_and_styles(self):
        html = ("<html><head><title>Pricing Page</title><style>.x{color:red}</style>"
                "<script>var secret = 'trackme';</script></head>"
                "<body><h1>Pricing</h1><p>The X2 costs <b>$4,999</b>.</p></body></html>")
        docs = self.load_one_format("pricing.html", html)
        text = doc_text(docs)
        self.assertIn("Pricing", text)
        self.assertIn("$4,999", text)
        self.assertNotIn("<p>", text)
        self.assertNotIn("trackme", text, "script content leaked into text")
        self.assertNotIn("color:red", text, "style content leaked into text")
        self.assertEqual(fmt(docs[0]), "html")

    def test_htm_extension(self):
        docs = self.load_one_format("a.htm", "<p>Hello htm</p>")
        self.assertIn("Hello htm", doc_text(docs))

    def test_csv(self):
        docs = self.load_one_format("prices.csv", "product,price\nX2,4999\nMini,799\n")
        text = doc_text(docs)
        for v in ["X2", "4999", "Mini", "799"]:
            self.assertIn(v, text)
        self.assertEqual(fmt(docs[0]), "csv")

    def test_json(self):
        docs = self.load_one_format("faq.json", json.dumps({"question": "Warranty?", "answer": "Two years"}))
        self.assertIn("Two years", doc_text(docs))

    def test_jsonl(self):
        rows = [{"text": "first record about apples"}, {"text": "second record about pears"}]
        docs = self.load_one_format("rows.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
        text = doc_text(docs)
        self.assertIn("apples", text)
        self.assertIn("pears", text)

    @unittest.skipUnless(has("docx"), "python-docx not installed")
    def test_docx(self):
        import docx
        d = docx.Document()
        d.add_heading("Employee Handbook", level=1)
        d.add_paragraph("Vacation is 25 days per year.")
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text = "Plan", "Price"
        t.cell(1, 0).text, t.cell(1, 1).text = "Gold", "99"
        p = self.tmp / "handbook.docx"
        d.save(p)
        docs = load_path(p)
        text = doc_text(docs)
        self.assertIn("Vacation is 25 days per year.", text)
        self.assertIn("Employee Handbook", text)
        self.assertIn("Gold", text, "docx table cells not extracted")
        self.assertEqual(fmt(docs[0]), "docx")

    @unittest.skipUnless(has("openpyxl"), "openpyxl not installed")
    def test_xlsx(self):
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Prices"
        ws.append(["product", "price"])
        ws.append(["X2", 4999])
        ws2 = wb.create_sheet("Staff")
        ws2.append(["name", "role"])
        ws2.append(["Alice Chen", "CEO"])
        p = self.tmp / "book.xlsx"
        wb.save(p)
        text = doc_text(load_path(p))
        for v in ["X2", "4999", "Alice Chen", "CEO"]:
            self.assertIn(v, text)

    @unittest.skipUnless(has("pypdf"), "pypdf not installed")
    def test_pdf(self):
        p = self.tmp / "policy.pdf"
        p.write_bytes(minimal_pdf(["Northwind refund window is 30 days.", "Contact support."]))
        docs = load_path(p)
        self.assertTrue(docs)
        self.assertIn("refund window is 30 days", doc_text(docs))
        self.assertEqual(fmt(docs[0]), "pdf")
        # page metadata is documented for pdf
        self.assertTrue(any(any("page" in k for k in d.metadata) for d in docs),
                        "pdf documents carry no page metadata")

    @unittest.skipUnless(has("pytesseract") and has("PIL"), "OCR deps not installed")
    def test_image_ocr_registered(self):
        keys = {k.lower().lstrip(".") for k in loaders.LOADERS}
        self.assertTrue(keys & {"png", "jpg", "jpeg"})

    def test_directory_recursive(self):
        self.write("a.md", "# A\n\nalpha text")
        self.write("sub/b.txt", "beta text")
        docs = load_path(self.tmp, recursive=True)
        text = doc_text(docs)
        self.assertIn("alpha", text)
        self.assertIn("beta", text)
        flat = load_path(self.tmp, recursive=False)
        self.assertIn("alpha", doc_text(flat))
        self.assertNotIn("beta", doc_text(flat))

    def test_ids_unique_and_stable(self):
        self.write("a.md", "alpha")
        self.write("b.md", "beta")
        ids1 = [d.id for d in load_path(self.tmp)]
        ids2 = [d.id for d in load_path(self.tmp)]
        self.assertEqual(len(ids1), len(set(ids1)))
        self.assertEqual(sorted(ids1), sorted(ids2), "document ids must be deterministic")


class ParserTests(unittest.TestCase):
    MD = ("# Product Guide\n\nIntro paragraph.\n\n## Pricing\n\n| plan | price |\n|---|---|\n| Gold | 99 |\n"
          "| Silver | 49 |\n\n## Code\n\n```python\nprint('hi')\n```\n\nClosing words.\n")

    def doc(self):
        return Document(id="g", text=self.MD, source="guide.md", metadata={"format": "md"})

    def test_parse_structure_kinds(self):
        from ragkit.ingestion.parser import parse_structure
        sections = parse_structure(self.doc())
        self.assertTrue(sections)
        kinds = {str(attr(s, "kind", "type", "category")).lower() for s in sections}
        joined = " ".join(kinds)
        self.assertIn("heading", joined)
        self.assertIn("table", joined)
        self.assertIn("code", joined)
        self.assertIn("paragraph", joined)
        texts = " ".join(str(attr(s, "text", "content")) for s in sections)
        self.assertIn("Gold", texts)
        self.assertIn("print('hi')", texts)

    def test_extract_tables(self):
        from ragkit.ingestion.parser import extract_tables
        tables = extract_tables(self.doc())
        self.assertEqual(len(tables), 1)
        s = strings_in(tables[0]) if not isinstance(tables[0], str) else {tables[0]}
        self.assertTrue(any("Gold" in x for x in s))
        self.assertTrue(any("49" in x for x in s))


class MetadataTests(unittest.TestCase):
    def test_extract_metadata(self):
        from ragkit.ingestion.metadata import extract_metadata
        text = ("# Refund Policy\n\nEffective 2024-03-15. The customer is able to return any of the items "
                "in the box for a refund within 30 days, and the money goes back to the card that was used.\n\n"
                "## Exceptions\n\nCustom robots are not refundable.")
        doc = Document(id="r", text=text, source="refund.md", metadata={"format": "md"})
        md = extract_metadata(doc)
        self.assertIsInstance(md, dict)
        self.assertEqual(pick(md, "title"), "Refund Policy")
        self.assertIn(str(pick(md, "format")).lower(), {"md", "markdown"})
        self.assertEqual(pick(md, "sha256"), hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertEqual(pick(md, "char_count", "chars", "num_chars"), len(text))
        wc = pick(md, "word_count", "words", "num_words")
        self.assertTrue(abs(wc - len(text.split())) <= 3, wc)
        self.assertIn("2024-03-15", " ".join(map(str, pick(md, "dates", "dates_found"))))
        heads = " ".join(map(str, strings_in(pick(md, "headings"))))
        self.assertIn("Exceptions", heads)
        self.assertEqual(str(pick(md, "language", "lang")).lower()[:2], "en")


class CleanerTests(unittest.TestCase):
    def test_collapse_whitespace(self):
        from ragkit.ingestion.cleaner import clean_text
        out = clean_text("alpha    beta\t\tgamma\n\n\n\n\ndelta  ")
        self.assertNotIn("  ", out)
        self.assertNotIn("\n\n\n", out)
        for w in ["alpha", "beta", "gamma", "delta"]:
            self.assertIn(w, out)

    def test_fix_hyphenation(self):
        from ragkit.ingestion.cleaner import clean_text
        self.assertIn("information", clean_text("important infor-\nmation here"))
        kept = clean_text("important infor-\nmation here", fix_hyphenation=False)
        self.assertNotIn("information", kept)

    def test_strip_boilerplate_page_numbers(self):
        # documented flag; "Page N of M" lines are the canonical boilerplate case
        from ragkit.ingestion.cleaner import clean_text
        text = "Real content line one.\nPage 3 of 10\nReal content line two."
        out = clean_text(text)
        self.assertIn("Real content line one.", out)
        self.assertNotIn("Page 3 of 10", out)
        self.assertIn("Page 3 of 10", clean_text(text, strip_boilerplate=False))

    def test_empty_and_unicode(self):
        from ragkit.ingestion.cleaner import clean_text
        self.assertEqual(clean_text("").strip(), "")
        self.assertIn("café", clean_text("café  naïve"))


class DedupTests(unittest.TestCase):
    BASE = ("Northwind Robotics ships the X2 warehouse robot to customers in Europe and North America. "
            "Each robot is tested for forty hours before it leaves the factory in Lyon. "
            "Support contracts include on-site repair within two business days.")

    def docs(self):
        return [
            Document(id="a", text=self.BASE, source="a.md"),
            Document(id="b", text=self.BASE, source="b.md"),                       # exact copy of a
            Document(id="c", text=self.BASE.replace("forty", "fourty"), source="c.md"),  # near copy
            Document(id="d", text="Completely different text about the cafeteria lunch menu and "
                                  "the vegetarian options available on Fridays in the Lyon office.", source="d.md"),
        ]

    def test_exact_duplicates(self):
        from ragkit.ingestion.dedup import exact_duplicates
        found = strings_in(exact_duplicates(self.docs()))
        self.assertTrue({"a", "b"} <= found or {"a.md", "b.md"} <= found, found)
        self.assertNotIn("c", found)
        self.assertNotIn("d", found)

    def test_near_duplicates(self):
        from ragkit.ingestion.dedup import near_duplicates
        found = strings_in(near_duplicates(self.docs(), threshold=0.7))  # 1 word changed in ~48: jaccard ~0.8
        self.assertTrue("c" in found or "c.md" in found, found)
        self.assertNotIn("d", found)
        self.assertNotIn("d.md", found)

    def test_near_duplicates_threshold_one_excludes_near(self):
        from ragkit.ingestion.dedup import near_duplicates
        found = strings_in(near_duplicates(self.docs()[2:], threshold=0.999))
        self.assertNotIn("c", found)

    def test_no_docs(self):
        from ragkit.ingestion.dedup import exact_duplicates, near_duplicates
        self.assertFalse(exact_duplicates([]))
        self.assertFalse(near_duplicates([]))


def _record(manifest, doc, chunk_ids):
    """Record a document as ingested, whatever the method is called."""
    for name in ("record", "update", "mark_ingested", "mark", "add", "commit"):
        fn = getattr(manifest, name, None)
        if callable(fn):
            try:
                return fn(doc, chunk_ids)
            except TypeError:
                return fn(doc.source, doc_sha(doc), chunk_ids)
    raise AssertionError("IngestManifest has no record/update method")


def doc_sha(doc):
    return hashlib.sha256(doc.text.encode("utf-8")).hexdigest()


class ManifestTests(TempDirTestCase):
    def mk(self, source, text):
        return Document(id=source, text=text, source=source)

    def plan_sets(self, plan):
        return {k: {source_of(x) for x in pick(plan, k)} for k in ("new", "changed", "unchanged", "removed")}

    def test_incremental_plan(self):
        from ragkit.ingestion.manifest import IngestManifest
        path = self.tmp / "manifest.json"
        m = IngestManifest(path)
        v1 = [self.mk("a.md", "alpha"), self.mk("b.md", "beta"), self.mk("c.md", "gamma")]
        p1 = self.plan_sets(m.plan(v1))
        self.assertEqual(p1["new"], {"a.md", "b.md", "c.md"})
        self.assertFalse(p1["changed"] | p1["unchanged"] | p1["removed"])
        for d in v1:
            _record(m, d, [f"{d.id}#0"])
        if hasattr(m, "save"):
            m.save()
        self.assertTrue(path.exists(), "manifest file not written")
        json.loads(path.read_text())  # valid JSON

        m2 = IngestManifest(path)  # reload from disk
        v2 = [self.mk("a.md", "alpha"), self.mk("b.md", "beta CHANGED"), self.mk("d.md", "delta")]
        p2 = self.plan_sets(m2.plan(v2))
        self.assertEqual(p2["new"], {"d.md"})
        self.assertEqual(p2["changed"], {"b.md"})
        self.assertEqual(p2["unchanged"], {"a.md"})
        self.assertEqual(p2["removed"], {"c.md"})


class RetryTests(unittest.TestCase):
    def run_retry(self, fn, **kw):
        from ragkit.ingestion.manifest import with_retry
        r = with_retry(fn, **kw)
        return r() if callable(r) else r

    def test_retry_succeeds_after_failures(self):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise IOError("transient")
            return "ok"
        self.assertEqual(self.run_retry(flaky, attempts=3, backoff=0), "ok")
        self.assertEqual(len(calls), 3)

    def test_retry_gives_up(self):
        calls = []

        def broken():
            calls.append(1)
            raise IOError("down")
        with self.assertRaises(IOError):
            self.run_retry(broken, attempts=2, backoff=0)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
