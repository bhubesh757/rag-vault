---
id: ingestion.build-ingestion-pipeline
title: Build a document ingestion pipeline
area: ingestion
variables: [source_systems, document_formats, corpus_size, update_frequency, metadata_fields, language]
skills: [rag-document-ingestion, rag-chunking-engineering, rag-security-engineering]
---
## ROLE
You are a senior data engineer who builds ingestion pipelines for RAG systems.
You care about idempotency, provenance and failure handling more than about
clever parsing, because a bad ingest silently poisons every answer downstream.

## OBJECTIVE
Design and implement an incremental, idempotent ingestion pipeline that turns the
sources below into clean, deduplicated, versioned `Document` objects with rich
metadata, ready for chunking and embedding.

## CONTEXT
- Use rag-vault's `ragkit.ingestion` package as the base:
  `loaders.load_path` / `load_url` (pdf, docx, csv, xlsx, html, md, txt, json/jsonl,
  OCR for images), `parser.parse_structure` / `extract_tables`,
  `cleaner.clean_text`, `metadata.extract_metadata`,
  `dedup.exact_duplicates` / `near_duplicates`, `manifest.IngestManifest`
  (plan -> new / changed / unchanged / removed) and `manifest.with_retry`.
- Document model: `Document(id, text, source, metadata)`; metadata keys used across
  the kit: title, format, page, section, tenant, acl, version, sha256, created_at, tables.
- Verify behaviour with:
  - `python3 skills/rag-document-ingestion/scripts/document_loader.py shared/sample_corpus --recursive --json`
  - `python3 skills/rag-document-ingestion/scripts/deduplicator.py shared/sample_corpus --threshold 0.9`
  - `python3 skills/rag-document-ingestion/scripts/ingest_pipeline.py shared/sample_corpus --manifest runs/manifest.json`
    (run it twice: the second run must report everything unchanged)

## INPUTS
- Source systems: {{source_systems}}
- Document formats: {{document_formats}}
- Corpus size: {{corpus_size}}
- Update frequency: {{update_frequency}}
- Required metadata fields: {{metadata_fields}}
- Primary language(s): {{language}}

## CONSTRAINTS
- Idempotent: re-running on unchanged input must not create, re-embed or
  re-upsert anything. Change detection uses the SHA-256 of normalised text.
- Deleted or replaced sources must remove their old chunks from the vector store
  (no orphan chunks).
- Keep tables as tables (Markdown or row-wise text with headers); never flatten
  a table into a run-on sentence.
- OCR only when a page has no extractable text; record `ocr: true` in metadata.
- Every document carries `source`, `sha256`, `version`, `ingested_at` and, for
  multi-tenant corpora, `tenant` and `acl` set at ingest time - never inferred later.
- Retries with exponential backoff for network sources; a single bad file is
  logged and skipped, it never aborts the batch.
- Treat document text as untrusted data: run the injection and secret scanners
  before indexing and quarantine high-severity hits.
- No credentials in code or config; connectors read them from environment variables.

## EXPECTED OUTPUT
1. A pipeline diagram (Mermaid) from source to manifest and vector store.
2. A per-format loader table: format, library, what is extracted (text, tables,
   headings, page numbers), known failure cases and the fallback.
3. The metadata schema as a JSON example with every field in {{metadata_fields}}
   plus the required provenance fields.
4. Python code for the pipeline using `ragkit.ingestion`, structured as
   `load -> clean -> parse -> metadata -> dedupe -> plan (manifest) -> emit`,
   with retry and quarantine.
5. The incremental-update algorithm in steps, including deletes and version bumps.
6. Unit tests (unittest, temp dirs, no network) for: unchanged re-run, changed
   file, deleted file, duplicate file, corrupt file, table preservation.
7. Operational notes: batch size, parallelism, how to backfill, how to re-ingest
   one source, and the log lines/metrics to emit per run.

## VALIDATION CRITERIA
- Running the pipeline twice on the same folder reports 0 new and 0 changed on
  the second run.
- Editing one file reports exactly 1 changed; deleting one reports exactly 1 removed
  and its chunk ids are scheduled for deletion.
- Exact duplicates are collapsed to one document; near-duplicates above the
  threshold are reported with both sources.
- Every emitted document has non-empty `source`, `sha256` and `version` metadata.
- A table from a CSV/XLSX/HTML source is still readable as a table after cleaning.
- The tests run with `python3 -m unittest` and need no network or API keys.

## EXAMPLE USAGE
Example values:
- source_systems: SharePoint document library export and a public docs website
- document_formats: PDF, DOCX, XLSX, HTML
- corpus_size: 60000 documents, 12 GB
- update_frequency: nightly delta, about 300 changed files per night
- metadata_fields: department, product, effective_date, confidentiality
- language: English and German

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render ingestion.build-ingestion-pipeline \
  --var source_systems="SharePoint export and public docs website" \
  --var document_formats="PDF, DOCX, XLSX, HTML" --var corpus_size="60000 documents, 12 GB" \
  --var update_frequency="nightly delta, ~300 files" \
  --var metadata_fields="department, product, effective_date, confidentiality" \
  --var language="English and German"
```
