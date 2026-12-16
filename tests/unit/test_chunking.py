"""Chunk boundaries and invariants for every chunking strategy."""
import re
import unittest

from tests.unit._helpers import bad_input_errors, attr, strings_in

from ragkit.chunking import strategies as S
from ragkit.chunking.strategies import chunk_document
from ragkit.models import Chunk, Document

ALL = ["fixed", "recursive", "token", "semantic", "structure", "markdown",
       "parent_child", "sliding_window", "table", "code"]

PROSE = " ".join(
    f"Sentence number {i} talks about warehouse robots, batteries and safety rules."
    + ("\n\n" if i % 4 == 3 else "")
    for i in range(40)
)

MD = """# Northwind Handbook

Welcome to the handbook. This document explains policies.

## Refunds

Customers can request a refund within 30 days of purchase. The refund window is strict.
Refunds go back to the original payment method.

## Pricing

| plan | price | seats |
|---|---|---|
| Gold | 99 | 10 |
| Silver | 49 | 5 |
| Bronze | 19 | 1 |

## Code sample

```python
def refund(order):
    if order.age_days <= 30:
        return order.total
    return 0
```

Closing paragraph about support hours and contact details.
"""

TABLE = MD[MD.index("| plan"):MD.index("| Bronze | 19 | 1 |") + len("| Bronze | 19 | 1 |")]
CODE = MD[MD.index("```python"):MD.index("    return 0\n```") + len("    return 0\n```")]


def words(text):
    return re.findall(r"[A-Za-z0-9]+", text)


class ChunkInvariants(unittest.TestCase):
    """Checks that must hold for every strategy on both prose and markdown."""

    def check(self, strategy, doc, **opts):
        chunks = chunk_document(doc, strategy, **opts)
        self.assertTrue(chunks, f"{strategy}: no chunks")
        for c in chunks:
            self.assertIsInstance(c, Chunk)
            self.assertEqual(c.doc_id, doc.id)
            self.assertTrue(c.text.strip(), f"{strategy}: empty chunk {c.id}")
            self.assertLessEqual(0, c.start)
            self.assertLessEqual(c.start, c.end)
            self.assertLessEqual(c.end, len(doc.text))
            # offsets must point at the chunk's text in the source document. Exception (documented in
            # strategies.table): table chunks repeat the header row, so start/end cover only the rows.
            if c.metadata.get("content") == "table":
                self.assertIn(doc.text[c.start:c.end].strip(), c.text)
            else:
                self.assertEqual(doc.text[c.start:c.end].strip(), c.text.strip(),
                                 f"{strategy}: chunk {c.id} text does not match doc.text[start:end]")
        ids = [c.id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)), f"{strategy}: duplicate chunk ids")
        leaves = [c for c in chunks if not re.fullmatch(re.escape(doc.id) + r"#p\d+", c.id)]
        self.assertEqual([c.index for c in leaves], list(range(len(leaves))),
                         f"{strategy}: indexes not 0..n-1")
        for c in leaves:
            self.assertEqual(c.id, f"{doc.id}#{c.index}")
        # nothing is lost: every word of the document lands in some chunk
        covered = set()
        for c in chunks:
            covered.update(words(c.text))
        missing = set(words(doc.text)) - covered
        self.assertFalse(missing, f"{strategy}: words dropped: {sorted(missing)[:10]}")
        return chunks

    def test_registry(self):
        for s in ALL:
            self.assertIn(s, S.STRATEGIES)

    def test_every_strategy_on_prose(self):
        doc = Document(id="prose", text=PROSE, source="prose.txt")
        for s in ALL:
            with self.subTest(strategy=s):
                self.check(s, doc, size=300, overlap=30)

    def test_every_strategy_on_markdown(self):
        doc = Document(id="md", text=MD, source="hb.md", metadata={"format": "md", "title": "Handbook"})
        for s in ALL:
            with self.subTest(strategy=s):
                self.check(s, doc, size=200, overlap=20)

    def test_empty_document(self):
        doc = Document(id="e", text="", source="e.txt")
        for s in ALL:
            with self.subTest(strategy=s):
                self.assertEqual(chunk_document(doc, s), [])

    def test_unknown_strategy(self):
        with self.assertRaises(bad_input_errors()):
            chunk_document(Document(id="x", text="abc", source="x"), "no-such-strategy")

    def test_metadata_inherited(self):
        doc = Document(id="m", text=PROSE, source="p.txt", metadata={"tenant": "acme", "acl": ["hr"]})
        for c in chunk_document(doc, "recursive", size=300, overlap=0):
            self.assertEqual(c.metadata.get("tenant"), "acme")
            self.assertEqual(c.metadata.get("acl"), ["hr"])


class SizeAndOverlap(unittest.TestCase):
    doc = Document(id="p", text=PROSE, source="p.txt")

    def assert_overlap(self, chunks, overlap):
        for a, b in zip(chunks, chunks[1:]):
            self.assertLess(b.start, a.end, f"{a.id}/{b.id} do not overlap")
            self.assertGreater(b.start, a.start, "chunks must advance")
            shared = a.end - b.start
            self.assertLessEqual(shared, overlap * 2 + 10, f"overlap {shared} far above {overlap}")

    def test_fixed_size_and_overlap(self):
        chunks = chunk_document(self.doc, "fixed", size=200, overlap=40)
        self.assertGreater(len(chunks), 5)
        for c in chunks:
            self.assertLessEqual(len(c.text), 200 + 20)
        self.assert_overlap(chunks, 40)

    def test_fixed_without_overlap_is_contiguous(self):
        chunks = chunk_document(self.doc, "fixed", size=200, overlap=0)
        for a, b in zip(chunks, chunks[1:]):
            self.assertGreaterEqual(b.start, a.end - 1)

    def test_sliding_window_overlap(self):
        # sliding_window counts sentences: window=5, stride=3 -> 2 sentences shared between neighbours
        from ragkit.textutil import split_sentences
        chunks = chunk_document(self.doc, "sliding_window", window=5, stride=3)
        self.assertGreater(len(chunks), 5)
        sents = split_sentences(PROSE)
        for a, b in zip(chunks, chunks[1:]):
            self.assertLess(b.start, a.end)
            shared = [s for s in sents if s[0] >= b.start and s[1] <= a.end]
            self.assertEqual(len(shared), 2, (a.id, b.id))

    def test_recursive_respects_size(self):
        chunks = chunk_document(self.doc, "recursive", size=250, overlap=0)
        for c in chunks:
            self.assertLessEqual(len(c.text), 250 + 20)

    def test_token_strategy_respects_token_budget(self):
        from ragkit.tokens import count_tokens
        chunks = chunk_document(self.doc, "token", size=40, overlap=5)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(count_tokens(c.text), 40 + 5)

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(bad_input_errors()):
            chunk_document(self.doc, "fixed", size=100, overlap=100)


class StructureAware(unittest.TestCase):
    doc = Document(id="hb", text=MD, source="hb.md", metadata={"format": "md", "title": "Northwind Handbook"})

    def test_markdown_headings_in_metadata(self):
        chunks = chunk_document(self.doc, "markdown", size=400, overlap=0)
        refund = [c for c in chunks if "30 days" in c.text]
        self.assertTrue(refund)
        self.assertIn("Refunds", " ".join(strings_in(refund[0].metadata)),
                      f"heading missing from metadata: {refund[0].metadata}")
        # no chunk spans two H2 sections
        for c in chunks:
            self.assertLessEqual(len(re.findall(r"^## ", c.text, re.M)), 1, c.text)

    def test_structure_headings_in_metadata(self):
        chunks = chunk_document(self.doc, "structure", size=400, overlap=0)
        pricing = [c for c in chunks if "Gold" in c.text]
        self.assertTrue(pricing)
        self.assertIn("Pricing", " ".join(strings_in(pricing[0].metadata)))

    def test_tables_never_split(self):
        # size smaller than the table: table-aware strategies keep it whole anyway
        for s in ["table", "markdown", "structure"]:
            with self.subTest(strategy=s):
                chunks = chunk_document(self.doc, s, size=80, overlap=0)
                holders = [c for c in chunks if "| Gold" in c.text]
                self.assertTrue(holders)
                self.assertTrue(any(TABLE in c.text for c in chunks), f"{s} split the table")
                for c in chunks:  # no chunk holds only a part of the table rows
                    if "| Silver" in c.text or "| Bronze" in c.text:
                        self.assertIn("| Gold", c.text)

    def test_code_blocks_never_split(self):
        for s in ["code", "markdown", "structure"]:
            with self.subTest(strategy=s):
                chunks = chunk_document(self.doc, s, size=80, overlap=0)
                self.assertTrue(any(CODE.strip() in c.text for c in chunks), f"{s} split the code block")

    def test_code_strategy_on_python_source(self):
        src = "\n\n".join(f"def f{i}(x):\n    y = x + {i}\n    return y * 2" for i in range(12))
        doc = Document(id="py", text=src, source="m.py", metadata={"format": "py"})
        chunks = chunk_document(doc, "code", size=80, overlap=0)
        for c in chunks:  # functions are atomic: every def has its return in the same chunk
            self.assertEqual(c.text.count("def "), c.text.count("return "), c.text)


class ParentChild(unittest.TestCase):
    def test_parent_ids(self):
        doc = Document(id="pc", text=PROSE, source="p.txt")
        chunks = chunk_document(doc, "parent_child", size=150, overlap=0, parent_size=600)
        children = [c for c in chunks if c.parent_id]
        self.assertTrue(children, "no child chunks carry parent_id")
        for c in children:
            self.assertRegex(c.parent_id, r"^pc#p\d+$")
        parents = {c.id: c for c in chunks if re.fullmatch(r"pc#p\d+", c.id)}
        if parents:  # if parents are returned, every child points to one and sits inside it
            for c in children:
                self.assertIn(c.parent_id, parents)
                p = parents[c.parent_id]
                self.assertTrue(p.start <= c.start and c.end <= p.end, (p.id, c.id))
                self.assertIn(c.text.strip(), p.text)
        self.assertGreater(len({c.parent_id for c in children}), 1)


class Analysis(unittest.TestCase):
    def test_stats_overlap_visualize(self):
        from ragkit.chunking.analysis import chunk_stats, overlap_report, visualize
        doc = Document(id="p", text=PROSE, source="p.txt")
        chunks = chunk_document(doc, "fixed", size=200, overlap=40)
        st = chunk_stats(chunks)
        self.assertEqual(attr(st, "count", "n", "chunks", "num_chunks"), len(chunks))
        rep = overlap_report(chunks)
        self.assertTrue(rep)
        html = visualize(PROSE, chunks, fmt="html")
        self.assertIn("<", html)
        txt = visualize(PROSE, chunks, fmt="text")
        self.assertIsInstance(txt, str)
        self.assertTrue(txt)
        self.assertTrue(chunk_stats([]) is not None)


if __name__ == "__main__":
    unittest.main()
