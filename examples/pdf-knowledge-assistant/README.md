# PDF knowledge assistant

Ask questions about PDF files and get answers that cite the file, page and chunk.
The demo generates a small three-page employee handbook PDF at run time (no
binary files in the repo), parses it with `pypdf`, chunks it, embeds it, stores
it in FAISS (or the in-memory store when `faiss-cpu` is missing) and answers
with `[chunk_id]` citations mapped back to pages.

```mermaid
flowchart LR
    subgraph Ingest
        P[PDF files] --> X[pypdf text per page<br/>+ page offsets] --> C[Recursive chunker<br/>400 chars, 40 overlap]
        C --> H[Contextual header<br/>title + section]
        H --> E[Embeddings<br/>mock or OpenAI]
        E --> V[(FAISS or memory store)]
        C --> B[(BM25 index)]
    end
    subgraph Answer
        Q[Question] --> HY[Hybrid search: dense + BM25, RRF]
        V --> HY
        B --> HY
        HY --> R[Lexical rerank, top 4]
        R --> L[LLM with citation prompt]
        L --> A[Answer + file / page / chunk citations]
    end
```

## Run

```bash
python3 examples/pdf-knowledge-assistant/run.py --mock                      # offline, no keys
python3 examples/pdf-knowledge-assistant/run.py --mock --pdf report.pdf --question "What changed in Q3?"
OPENAI_API_KEY=... python3 examples/pdf-knowledge-assistant/run.py --pdf report.pdf   # real models
python3 -m unittest discover -s examples/pdf-knowledge-assistant/tests
```

Expected `--mock` output: four questions, three answered with a citation such as
`employee_handbook.pdf p.2 [employee-handbook-...#1]`, and "I don't know based on
the provided documents." for the question the PDF does not cover.

## Files

| File | What it does |
|---|---|
| `pdf_assistant.py` | `minimal_pdf()` PDF writer, `PdfAssistant` (ingest, ask, page citations) |
| `run.py` | Demo CLI (`--mock`, `--pdf`, `--question`, `--store`) |
| `sample_docs/handbook_pages.json` | Text of the generated sample PDF |
| `sample_docs/questions.txt` | More questions to try |
| `tests/test_pdf_assistant.py` | Unit tests (mock mode, temp dirs) |

## Production notes

- Scanned PDFs have no text layer: `load_pdf` flags them with `needs_ocr`; route those through OCR
  (pytesseract, or a layout model) before chunking.
- Keep page offsets: citations with page numbers are what users check first.
- Persist the index (`PdfAssistant(index_path=...)`) and re-ingest only changed files
  (see `skills/rag-document-ingestion/scripts/ingest_pipeline.py`).
