# Formats and extraction pitfalls

## PDF

- **Text order**: multi-column layouts come out interleaved. Check a sample with
  `document_loader.py FILE --json`; if columns mix, use a layout-aware extractor
  (for example pdfplumber or a vision model) for that source.
- **Hyphenation and line breaks**: `clean_text(fix_hyphenation=True)` joins
  `infor-\nmation`; it leaves real hyphens (`state-of-the-art`) alone.
- **Headers, footers, page numbers**: repeated lines on most pages are boilerplate;
  `strip_boilerplate=True` removes lines that repeat on a majority of pages.
- **No text layer**: a page with fewer than ~20 characters is probably scanned.
  OCR it and set `metadata["ocr"] = True` so you can measure OCR-specific errors.
- **Page numbers**: keep `page` metadata per chunk; users trust citations they can open.

## OCR

- Needs the `tesseract` binary plus `pytesseract` and `Pillow`.
- Install language packs and pass the language (`eng+deu`) for non-English text.
- Upscale low-resolution scans to ~300 DPI before OCR; deskew if needed.
- OCR text in tables is unreliable; prefer the native table source when it exists.

## DOCX

- Paragraph styles give headings (`Heading 1..n`): keep them as the section path.
- Tables are separate from paragraphs in the object model; extract both in document order.
- Tracked changes and comments are not body text; decide explicitly whether to include them.

## CSV and Excel

- Keep the header with every row (`column: value; column: value`) so a single row
  is self-describing after chunking.
- Excel: read cached values, not formulas; record the sheet name; unmerge merged cells
  by repeating the value.
- Large sheets: one row (or a small group of rows) per chunk; add the sheet and table
  name as a contextual header.

## HTML and web pages

- Strip `script`, `style`, `nav`, `footer`, cookie banners and repeated menus.
- Convert headings to the section path, tables to Markdown, links to text + URL.
- `load_url` must only fetch allowlisted hosts (SSRF), follow a bounded number of
  redirects, time out (default 20 s), and record the final URL and fetch time.

## JSON / JSONL

- Flatten nested objects into `path.to.field: value` lines; keep ids as metadata.
- JSONL: one record per Document is usually right (tickets, FAQs, products).

## Encoding

- Read as UTF-8 with a fallback (`utf-8-sig`, then `latin-1`) and normalise to NFC.
- Replace non-breaking spaces and zero-width characters; zero-width characters are
  also a known prompt-injection hiding trick.

## What "good" looks like

For each source type, keep a small golden sample and assert in a unit test that:
the title is right, a known sentence is present verbatim, a known table cell is
present with its header, and the page or section metadata is set.
