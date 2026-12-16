#!/usr/bin/env python3
"""PDF knowledge assistant demo: build a sample PDF, index it and answer questions with page citations.

    python3 examples/pdf-knowledge-assistant/run.py --mock
    python3 examples/pdf-knowledge-assistant/run.py --mock --pdf my.pdf --question "What is the leave policy?"
    OPENAI_API_KEY=... python3 examples/pdf-knowledge-assistant/run.py --pdf handbook.pdf

--mock uses deterministic mock embeddings and LLM (no network, no keys).
Exit 1 when a built-in demo question is answered incorrectly.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

if "--mock" in sys.argv[1:]:  # mock mode never touches the network (no tiktoken download)
    os.environ.setdefault("RAGKIT_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_assistant import PdfAssistant, write_sample_pdf  # noqa: E402

DEMO = [
    ("How many vacation days do full-time employees receive?", "25 vacation days"),
    ("How long must passwords be?", "14 characters"),
    ("When must a lost laptop be reported?", "24 hours"),
    ("What is the parking policy for visitors?", None),  # not in the PDF -> "I don't know"
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="mock embeddings + LLM, no network")
    ap.add_argument("--pdf", action="append", help="PDF to index (default: generated sample handbook)")
    ap.add_argument("--question", action="append", help="question to ask (default: demo questions)")
    ap.add_argument("--store", choices=["faiss", "memory"], help="vector store (default: faiss if installed)")
    a = ap.parse_args()
    try:
        import pypdf  # noqa: F401
    except ImportError:
        print("this example needs pypdf: pip install -r examples/pdf-knowledge-assistant/requirements.txt",
              file=sys.stderr)
        return 3
    with tempfile.TemporaryDirectory(prefix="pdf-assistant-") as tmp:
        pdfs = a.pdf or [str(write_sample_pdf(Path(tmp) / "employee_handbook.pdf"))]
        for p in pdfs:
            if not Path(p).is_file():
                print(f"error: PDF not found: {p}", file=sys.stderr)
                return 2
        try:
            bot = PdfAssistant(mock=a.mock, store=a.store)
        except Exception as exc:  # noqa: BLE001 - e.g. missing API key without --mock
            print(f"error: {exc}\nhint: run with --mock to use offline mock models", file=sys.stderr)
            return 2
        report = bot.add_pdfs(pdfs)
        print(f"indexed {report.documents} PDF(s) -> {report.chunks} chunks in the {bot.backend} store")
        questions = [(q, None) for q in a.question] if a.question else DEMO
        failures = 0
        for q, expect in questions:
            ans = bot.ask(q)
            print(f"\nQ: {q}\nA: {ans.answer}")
            for c in bot.cite(ans):
                print(f"   cited: {c}")
            if a.question or not a.mock:
                continue
            ok = (expect.lower() in ans.answer.lower() and ans.citations) if expect else not ans.citations
            if not ok:
                failures += 1
                print(f"   UNEXPECTED (wanted {'a citation containing ' + repr(expect) if expect else 'no answer'})")
    print(f"\n{'all demo answers correct' if not failures else f'{failures} demo answer(s) wrong'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
