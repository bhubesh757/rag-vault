"""PDF knowledge assistant: parse PDFs, chunk, embed, store (FAISS when installed, else memory), answer with page citations.

    from pdf_assistant import PdfAssistant, write_sample_pdf
    pdf = write_sample_pdf("handbook.pdf")
    bot = PdfAssistant(mock=True)
    bot.add_pdfs([pdf])
    ans = bot.ask("How many vacation days do employees get?")
    print(ans.answer, bot.cite(ans))
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any


def _ensure_ragkit() -> None:
    """Make ``import ragkit`` work from the repo, with RAG_VAULT_HOME, or a pip install of shared/."""
    here = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("RAG_VAULT_HOME"):
        candidates.append(Path(os.environ["RAG_VAULT_HOME"]).expanduser() / "shared")
    candidates += [p / "shared" for p in here.parents]
    for c in candidates:
        if (c / "ragkit" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return


_ensure_ragkit()

from ragkit._optional import has  # noqa: E402
from ragkit.models import Answer, RAGConfig  # noqa: E402
from ragkit.pipeline import RAGPipeline  # noqa: E402

# ------------------------------------------------------------------ sample PDF
SAMPLE_SPEC = Path(__file__).resolve().parent / "sample_docs" / "handbook_pages.json"
SAMPLE_PAGES = json.loads(SAMPLE_SPEC.read_text(encoding="utf-8"))["pages"] if SAMPLE_SPEC.exists() else [
    ["Northwind Robotics Employee Handbook", "Full-time employees receive 25 vacation days per year."]]


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def minimal_pdf(pages: list[list[str]], title: str = "Sample") -> bytes:
    """A small valid multi-page PDF with real (extractable) Helvetica text. No dependencies."""
    objs: list[str] = []
    page_ids, content_ids = [], []
    n_pages = len(pages)
    # object numbers: 1 catalog, 2 pages, 3 font, 4 info, then (page, content) pairs
    for i in range(n_pages):
        page_ids.append(5 + 2 * i)
        content_ids.append(6 + 2 * i)
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n_pages} >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs.append(f"<< /Title ({_pdf_escape(title)}) /Producer (rag-vault minimal_pdf) >>")
    for i, lines in enumerate(pages):
        stream = "BT /F1 12 Tf 72 720 Td 16 TL " + " ".join(f"({_pdf_escape(l)}) Tj T*" for l in lines) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_ids[i]} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for o in offsets:
        out.write(f"{o:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def write_sample_pdf(path: str | Path, pages: list[list[str]] | None = None) -> Path:
    """Write the sample employee handbook PDF (or your ``pages``) to ``path``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(minimal_pdf(pages or SAMPLE_PAGES, title="Northwind Robotics Employee Handbook"))
    return p


# ------------------------------------------------------------------ assistant
class PdfAssistant:
    """Thin layer over :class:`ragkit.pipeline.RAGPipeline` tuned for PDFs."""

    def __init__(self, mock: bool = True, store: str | None = None, index_path: str | None = None,
                 llm: str | None = None, embedder: str | None = None) -> None:
        backend = store or ("faiss" if has("faiss") and has("numpy") else "memory")
        cfg = RAGConfig.from_dict({
            "chunking": {"strategy": "recursive", "size": 400, "overlap": 40, "contextual_headers": True},
            "embedding": {"provider": "mock" if mock else (embedder or os.environ.get("EMBEDDING_PROVIDER", "openai"))},
            "store": {"backend": backend, "path": index_path},
            "retrieval": {"mode": "hybrid", "k": 4, "rerank": "lexical", "max_context_tokens": 1500},
            "generation": {"provider": "mock" if mock else (llm or os.environ.get("LLM_PROVIDER", "openai"))},
        })
        self.backend = backend
        self.index_path = index_path
        self.rag = RAGPipeline(cfg)

    def add_pdfs(self, paths: list[str | Path]) -> Any:
        """Parse and index PDFs (pypdf). Pages with no extractable text are reported as needing OCR."""
        report = self.rag.ingest([str(p) for p in paths])
        if self.index_path:
            self.rag.save(self.index_path)
        return report

    def ask(self, question: str) -> Answer:
        return self.rag.query(question)

    @staticmethod
    def cite(ans: Answer) -> list[str]:
        """Human-readable citations: ``file.pdf p.N [chunk_id]``."""
        by_id = {h.chunk.id: h.chunk for h in ans.hits}
        out = []
        for c in ans.citations:
            ch = by_id.get(c.chunk_id)
            page = ch.metadata.get("page") if ch else None
            out.append(f"{Path(c.source).name}{f' p.{page}' if page else ''} [{c.chunk_id}]")
        return out
