---
name: rag-document-ingestion
description: Builds and debugs document ingestion for RAG - loading PDF, DOCX, CSV, Excel, HTML, Markdown, JSON and web URLs, OCR for scanned images, table extraction, structure parsing, text cleaning, metadata extraction, exact and near-duplicate detection, document versioning, incremental (delta) ingestion with a manifest, and retries. Use when someone needs to ingest, load, parse, clean or index documents for a RAG system, sees garbled PDF text, lost tables, duplicate chunks or stale documents, or asks how to re-ingest only what changed. Includes document_loader.py, document_parser.py, metadata_extractor.py, document_cleaner.py, deduplicator.py and ingest_pipeline.py.
---

# RAG document ingestion

Ingestion is where most RAG quality is lost and nobody looks. A PDF that parses
into hyphenated fragments, a table flattened into a run-on sentence, or a
deleted policy still in the index will produce confident wrong answers no
reranker can fix. Make ingestion idempotent, observable and incremental.

## When to use

- Building the load -> parse -> clean -> dedupe -> version pipeline for a new corpus
- A new format or source (SharePoint export, website, data dump, scanned forms)
- Answers quote garbled text, miss table values, or cite outdated documents
- The nightly job re-embeds everything; you want delta ingestion
- Duplicate or near-duplicate documents crowd out the right answer

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 6 and 9 for the ingestion module.

## Pipeline

```mermaid
flowchart LR
    SRC[Files and URLs] --> VAL[Validate source against allowlist]
    VAL --> LD[Load by format]
    LD --> OCR{Text layer?}
    OCR -->|no| T[OCR]
    OCR -->|yes| PS[Parse structure and tables]
    T --> PS
    PS --> CL[Clean text]
    CL --> MD[Extract metadata and sha256]
    MD --> DD[Exact and near dedupe]
    DD --> PL{Manifest plan}
    PL -->|new or changed| OUT[Chunk, embed, upsert]
    PL -->|removed| DEL[Delete old chunk ids]
    PL -->|unchanged| SKIP[Skip]
    OUT --> MF[(Manifest)]
    DEL --> MF
```

## Workflow

1. **Inventory the sources**: formats, sizes, how they change, who may read them.
   Run `document_loader.py` on a sample and look at the output before designing anything.
2. **Validate sources**: local paths must stay inside the ingest root; URLs must be
   on an allowlist (`ragkit.security.sources.validate_source`).
3. **Load** with the format registry (`ragkit.ingestion.loaders.LOADERS`);
   one bad file is logged and skipped, never fatal.
4. **Parse structure** (`parse_structure`): headings, paragraphs, tables, code
   blocks; keep the section path for citations.
5. **Clean** (`clean_text`): fix hyphenation, collapse whitespace, strip repeated
   headers/footers and boilerplate. Never rewrite content.
6. **Extract metadata** (`extract_metadata`): title, format, language, dates,
   headings, `sha256`; add `tenant`, `acl`, `version`, `source` at ingest time.
7. **Deduplicate**: exact by hash, near-duplicate by MinHash/SimHash (`dedup`).
8. **Plan with the manifest** (`IngestManifest.plan`): new, changed, unchanged,
   removed. Only new/changed go to chunking and embedding; removed delete their chunk ids.
9. **Scan** before indexing (skill `rag-security-engineering`): injection,
   poisoning, PII, secrets; quarantine high findings.
10. **Record** the run: counts per state, failures, duration; update the manifest last.

## Format guide

| Format | Loader (optional package) | Keep | Watch out for |
|---|---|---|---|
| PDF | `pypdf` | Page numbers, text per page | Hyphenation, two-column order, headers/footers, no text layer (needs OCR) |
| Scanned PDF / image | `pytesseract` + `Pillow` | `ocr: true`, page | OCR errors on tables; set language packs |
| DOCX | `python-docx` | Headings, tables, lists | Tracked changes, text boxes |
| CSV | stdlib `csv` | Header row with every row | Very wide rows; one row per chunk often best |
| Excel (xlsx) | `openpyxl` | Sheet name, header row | Merged cells, formulas (read cached values) |
| HTML | stdlib `html.parser` | Headings, tables, links | Nav, cookie banners, scripts - strip boilerplate |
| Markdown / txt | stdlib | Heading hierarchy, code fences | Front matter |
| JSON / JSONL | stdlib `json` | Field names as labels | Deep nesting; flatten to `key: value` lines |
| Web URL | `urllib` (`load_url`) | Final URL, fetch time | SSRF (allowlist), robots, timeouts, redirects |

Missing optional packages raise `MissingDependency` with the `pip install` line;
CLIs exit with code 3.

## Decisions

| Decision | Default | Trade-off |
|---|---|---|
| Change detection | SHA-256 of cleaned text | Ignores cosmetic file changes; misses metadata-only changes (hash metadata too if ACLs change) |
| Document id | Stable from source path/URL, not from content | Content-based ids break versioning |
| Versioning | Integer `version` bumped on change, old chunks deleted | Keep old versions only if users need history (add `valid_from/valid_to`) |
| Near-duplicate threshold | 0.9 Jaccard on shingles | Lower catches more template docs but risks merging versions |
| Tables | Markdown table or one row per line with headers repeated | Row-per-chunk is best for lookup tables, Markdown for small tables |
| OCR | Only when no text layer | OCR everything is slow and noisier |
| Retries | 3 attempts, exponential backoff 0.5 s base | Network sources only; parse errors are not retried |
| Batch size | 100-500 documents per batch | Larger batches = fewer API calls, bigger blast radius on failure |

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Words split like "infor- mation" | PDF hyphenation | `clean_text(fix_hyphenation=True)` |
| Table numbers answered wrong | Table flattened | `document_parser.py --tables`; table-aware chunking |
| Old policy still cited | Deletes not propagated | Manifest `removed` -> `delete_where({"doc_id": ...})` |
| Everything re-embedded nightly | No change detection | `ingest_pipeline.py --manifest` |
| Same answer cited from 5 copies | Duplicates | `deduplicator.py` before chunking |
| Empty documents | Scanned PDF, no OCR | Install OCR extras; check `ocr` flag |
| Ingest job dies on one file | No per-file error handling | Skip-and-log; report failures at the end |
| Users see restricted docs | ACL not set at ingest | Set `acl`/`tenant` metadata from the source system |

## Tools

Run from this skill's folder. All tools work offline on the sample data.

```bash
# Load files or a URL into Documents (format detected by extension)
python3 scripts/document_loader.py data/ --recursive
python3 scripts/document_loader.py data/ --recursive --json
python3 scripts/document_loader.py --url https://example.com/docs/page.html

# Structure: headings, paragraphs, tables, code blocks
python3 scripts/document_parser.py ../../shared/sample_corpus/products.md --tables
python3 scripts/document_parser.py ../../shared/sample_corpus/products.md --json

# Metadata: title, format, language, counts, dates, headings, sha256
python3 scripts/metadata_extractor.py data/ --json

# Cleaning
python3 scripts/document_cleaner.py data/messy.txt --out runs/clean.txt

# Exact and near duplicates
python3 scripts/deduplicator.py data/ --threshold 0.9 --json

# Incremental ingest: run twice, the second run reports everything unchanged
python3 scripts/ingest_pipeline.py data/ --manifest runs/manifest.json --store-path runs/index.json
python3 scripts/ingest_pipeline.py data/ --manifest runs/manifest.json --store-path runs/index.json --retries 3
```

Library use:

```python
from ragkit.ingestion.loaders import load_path
from ragkit.ingestion.cleaner import clean_text
from ragkit.ingestion.manifest import IngestManifest

docs = load_path("docs/", recursive=True)
plan = IngestManifest("runs/manifest.json").plan(docs)   # new / changed / unchanged / removed
```

Prompt for a full pipeline design: `ingestion.build-ingestion-pipeline`
(render it with the `rag-prompt-engineering` skill's `prompt_render.py show ingestion.build-ingestion-pipeline`).

## Connections

- Before: `rag-architecture-design` decides sources, freshness and tenancy.
- Next: `rag-chunking-engineering` turns Documents into Chunks (keep `section`, `page`).
- Next: `rag-embedding-engineering` embeds only new/changed chunks.
- Deletes and upserts: `rag-vector-database`.
- Scanning and source validation: `rag-security-engineering`.
- Async ingestion queue and job status API: `rag-production-engineering`.

## Example prompts

- "Ingest this folder of PDFs, Word files and spreadsheets and show me what text you get from each."
- "Our tables come out as garbage after ingestion. Fix the parsing."
- "Make the nightly ingest incremental so only changed documents are re-embedded."
- "Find duplicate and near-duplicate documents in this corpus."
- "Add OCR for scanned contracts and keep page numbers for citations."

## Further reading

- [references/formats-and-pitfalls.md](references/formats-and-pitfalls.md) - per-format extraction notes, OCR tuning, encoding issues
- [references/incremental-ingestion.md](references/incremental-ingestion.md) - manifest schema, delete propagation, versioning, retries, backfills
