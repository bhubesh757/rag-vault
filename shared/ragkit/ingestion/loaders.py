"""Document loaders: files (pdf, docx, csv, xlsx, html, md, txt, json, jsonl, images) and URLs.

``LOADERS`` maps a lowercase extension to a callable ``(path) -> list[Document]``.
Optional formats import their library lazily and raise ``MissingDependency``.
"""
from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from .._optional import require
from ..errors import IngestionError, SecurityError
from ..log import get_logger
from ..models import Document
from ..textutil import sha256, slug

log = get_logger("ingestion.loaders")

MAX_FILE_BYTES = int(os.environ.get("RAGKIT_MAX_FILE_BYTES", 50 * 1024 * 1024))
MAX_URL_BYTES = int(os.environ.get("RAGKIT_MAX_URL_BYTES", 10 * 1024 * 1024))


def make_doc_id(source: str) -> str:
    """Stable, id-safe document id: slug of the file name + short hash of the full source."""
    name = Path(source.split("?")[0]).stem or "doc"
    return f"{slug(name, 32)}-{sha256(source)[:8]}"


def _doc(path: Path | str, text: str, fmt: str, **meta: Any) -> Document:
    source = str(path)
    md: dict[str, Any] = {"format": fmt, "title": meta.pop("title", None) or Path(source).stem.replace("_", " "),
                          "sha256": sha256(text)}
    try:
        md["created_at"] = datetime.fromtimestamp(Path(source).stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        md["created_at"] = datetime.now(timezone.utc).isoformat()
    md.update({k: v for k, v in meta.items() if v is not None})
    return Document(id=make_doc_id(source), text=text, source=source, metadata=md)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- text formats
def load_text(path: Path) -> list[Document]:
    fmt = "markdown" if path.suffix.lower() in (".md", ".markdown") else "text"
    text = _read_text(path)
    title = None
    if fmt == "markdown":
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
    return [_doc(path, text, fmt, title=title)]


class _HTMLText(HTMLParser):
    """HTML -> markdown-ish text; drops script/style/nav/hidden elements, keeps headings, lists, tables."""

    SKIP = {"script", "style", "noscript", "template", "svg", "head"}
    BLOCK = {"p", "div", "section", "article", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
             "pre", "blockquote", "table", "ul", "ol", "header", "footer", "main"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self.hidden_text: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        style = a.get("style", "").replace(" ", "").lower()
        hidden = "hidden" in a or "display:none" in style or "visibility:hidden" in style \
            or a.get("aria-hidden") == "true" and tag not in ("svg",)
        if self._hidden or hidden:
            self._hidden += 1
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "table":
            self._table = []
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._hidden:
            self._hidden -= 1
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._table is not None:
                self._table.append(self._row)
            self.out.append("\n| " + " | ".join(self._row) + " |")
            self._row = None
        elif tag == "table" and self._table is not None:
            if self._table:
                self.tables.append(self._table)
            self._table = None
            self.out.append("\n")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._hidden:
            if data.strip():
                self.hidden_text.append(data.strip())
            return
        if self._cell is not None:
            self._cell.append(data)
            return
        self.out.append(data)

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [" ".join(line.split()) if not line.startswith("|") else line.strip()
                 for line in raw.splitlines()]
        text = "\n".join(lines)
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")
        return text.strip()


def html_to_text(html: str) -> tuple[str, str, list[list[list[str]]], list[str]]:
    """Return (text, title, tables, hidden_text) for an HTML string."""
    p = _HTMLText()
    p.feed(html)
    p.close()
    return p.text(), p.title.strip(), p.tables, p.hidden_text


def load_html(path: Path) -> list[Document]:
    text, title, tables, hidden = html_to_text(_read_text(path))
    meta: dict[str, Any] = {"title": title or None, "tables": tables}
    if hidden:
        meta["hidden_text"] = hidden[:20]
    return [_doc(path, text, "html", **meta)]


def _rows_to_text(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def load_csv(path: Path) -> list[Document]:
    text = _read_text(path)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    if not rows:
        return [_doc(path, "", "csv")]
    header, body = rows[0], rows[1:]
    body_text = _rows_to_text(header, body)
    return [_doc(path, body_text, "csv", tables=[[header] + body], rows=len(body), columns=header)]


def load_xlsx(path: Path) -> list[Document]:
    openpyxl = require("openpyxl", "openpyxl", "Excel ingestion")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts, tables = [], []
    sheets = list(wb.sheetnames)
    for ws in wb.worksheets:
        rows = [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c.strip() for c in r)]
        if not rows:
            continue
        tables.append(rows)
        parts.append(f"## Sheet: {ws.title}\n\n" + _rows_to_text(rows[0], rows[1:]))
    wb.close()
    return [_doc(path, "\n\n".join(parts), "xlsx", tables=tables, sheets=sheets)]


def load_pdf(path: Path) -> list[Document]:
    pypdf = require("pypdf", "pypdf", "PDF ingestion")
    try:
        reader = pypdf.PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types
        raise IngestionError(f"{path}: cannot read PDF: {exc}") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise IngestionError(f"{path}: encrypted PDF") from exc
    parts, offsets, pos = [], [], 0
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        offsets.append(pos)
        parts.append(txt)
        pos += len(txt) + 2
    text = "\n\n".join(parts)
    title = None
    try:
        title = (reader.metadata or {}).get("/Title")
    except Exception:  # noqa: BLE001
        pass
    meta: dict[str, Any] = {"title": title, "page_count": len(reader.pages), "page_offsets": offsets}
    if len(text.strip()) < 20 * max(1, len(reader.pages)):
        meta["needs_ocr"] = True
    return [_doc(path, text, "pdf", **meta)]


def load_docx(path: Path) -> list[Document]:
    docx = require("docx", "python-docx", "DOCX ingestion")
    d = docx.Document(str(path))
    parts, tables = [], []
    for para in d.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            lvl = "".join(ch for ch in style if ch.isdigit()) or "1"
            parts.append("#" * min(int(lvl), 6) + " " + t)
        elif style == "title":
            parts.append("# " + t)
        else:
            parts.append(t)
    for tbl in d.tables:
        rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
        if rows:
            tables.append(rows)
            parts.append(_rows_to_text(rows[0], rows[1:]))
    title = d.core_properties.title or None
    return [_doc(path, "\n\n".join(parts), "docx", title=title, tables=tables)]


def load_json(path: Path) -> list[Document]:
    raw = _read_text(path)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IngestionError(f"{path}: invalid JSON: {exc}") from exc
    return [_doc(path, _json_text(data), "json")]


def _json_text(data: Any, prefix: str = "") -> str:
    """Flatten JSON to 'key.path: value' lines (readable and searchable)."""
    lines: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                lines.append(_json_text(v, key))
            else:
                lines.append(f"{key}: {v}")
    elif isinstance(data, list):
        for i, v in enumerate(data):
            key = f"{prefix}[{i}]"
            if isinstance(v, (dict, list)):
                lines.append(_json_text(v, key))
            else:
                lines.append(f"{key}: {v}")
    else:
        lines.append(f"{prefix}: {data}" if prefix else str(data))
    return "\n".join(x for x in lines if x)


def load_jsonl(path: Path) -> list[Document]:
    """One Document per line when lines have a 'text' field; otherwise one flattened document."""
    docs: list[Document] = []
    rows: list[Any] = []
    for n, line in enumerate(_read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise IngestionError(f"{path}:{n}: invalid JSON line: {exc}") from exc
    if rows and all(isinstance(r, dict) and "text" in r for r in rows):
        for i, r in enumerate(rows):
            src = f"{path}#L{i + 1}"
            meta = {k: v for k, v in r.items() if k not in ("text", "id", "source")}
            d = _doc(path, str(r["text"]), "jsonl", title=r.get("title"), **{k: v for k, v in meta.items() if k != "title"})
            d.id = str(r.get("id") or make_doc_id(src))
            d.source = str(r.get("source") or src)
            docs.append(d)
        return docs
    return [_doc(path, "\n".join(_json_text(r) for r in rows), "jsonl")]


def load_image(path: Path) -> list[Document]:
    pytesseract = require("pytesseract", "pytesseract", "OCR (also needs the tesseract binary)")
    pil = require("PIL.Image", "Pillow", "OCR")
    try:
        text = pytesseract.image_to_string(pil.open(path))
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"{path}: OCR failed: {exc}") from exc
    return [_doc(path, text.strip(), "image", ocr=True)]


LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".txt": load_text, ".md": load_text, ".markdown": load_text, ".rst": load_text, ".log": load_text,
    ".html": load_html, ".htm": load_html,
    ".csv": load_csv, ".tsv": load_csv,
    ".xlsx": load_xlsx, ".xlsm": load_xlsx,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".json": load_json, ".jsonl": load_jsonl,
    ".png": load_image, ".jpg": load_image, ".jpeg": load_image, ".tif": load_image, ".tiff": load_image,
    ".py": load_text, ".js": load_text, ".ts": load_text, ".java": load_text, ".go": load_text,
}

SKIP_NAMES = {"eval.jsonl", "manifest.json"}


def iter_files(path: str | Path, recursive: bool = True) -> list[Path]:
    """Supported files under ``path`` (a file or a directory), sorted, hidden files skipped."""
    p = Path(path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise IngestionError(f"path not found: {p}")
    it = p.rglob("*") if recursive else p.glob("*")
    out = []
    for f in sorted(it):
        rel = f.relative_to(p)
        if any(part.startswith(".") for part in rel.parts) or not f.is_file():
            continue
        if f.is_symlink() and p.resolve() not in f.resolve().parents:
            log.warning("skipping symlink outside %s: %s", p, f)
            continue
        if f.suffix.lower() in LOADERS and f.name not in SKIP_NAMES:
            out.append(f)
    return out


def load_file(path: str | Path) -> list[Document]:
    """Load one file with the loader for its extension."""
    p = Path(path)
    loader = LOADERS.get(p.suffix.lower())
    if loader is None:
        raise IngestionError(f"{p}: unsupported format '{p.suffix}' (supported: {', '.join(sorted(LOADERS))})")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise IngestionError(f"{p}: larger than RAGKIT_MAX_FILE_BYTES={MAX_FILE_BYTES}")
    return loader(p)


def load_path(path: str | Path, recursive: bool = True, *, skip_errors: bool = True) -> list[Document]:
    """Load every supported file under ``path``.

    With ``skip_errors`` a bad file is logged and skipped (its error is kept in
    ``load_path.errors``); ``MissingDependency`` always propagates when nothing loaded.
    """
    docs: list[Document] = []
    errors: list[str] = []
    for f in iter_files(path, recursive):
        try:
            docs.extend(load_file(f))
        except Exception as exc:  # noqa: BLE001
            if not skip_errors:
                raise
            errors.append(f"{f}: {exc}")
            log.warning("skipped %s: %s", f, exc)
    load_path.errors = errors  # type: ignore[attr-defined]
    return docs


load_path.errors = []  # type: ignore[attr-defined]


def load_url(url: str, timeout: float = 20, *, allowlist: list[str] | None = None,
             max_bytes: int = MAX_URL_BYTES) -> list[Document]:
    """Fetch ``url`` (http/https only) and load it as HTML, PDF, JSON or text.

    The URL is checked with :func:`ragkit.security.sources.validate_source`
    (scheme, private/loopback address block, optional domain allowlist) and the
    final URL after redirects is checked again.
    """
    from ..security.sources import validate_source

    check = validate_source(url, allowlist or [])
    if not check.allowed:
        raise SecurityError(f"URL not allowed: {check.reason}")
    req = urllib.request.Request(url, headers={"User-Agent": "ragkit/1.0 (+document-ingestion)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated above
            final = resp.geturl()
            recheck = validate_source(final, allowlist or [])
            if not recheck.allowed:
                raise SecurityError(f"redirect target not allowed: {recheck.reason}")
            ctype = resp.headers.get("Content-Type", "").lower()
            data = resp.read(max_bytes + 1)
    except SecurityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"{url}: fetch failed: {exc}") from exc
    if len(data) > max_bytes:
        raise IngestionError(f"{url}: response larger than {max_bytes} bytes")
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "download.pdf"
            tmp.write_bytes(data)
            doc = load_pdf(tmp)[0]
        text, fmt, meta = doc.text, "pdf", {k: v for k, v in doc.metadata.items() if k not in ("format", "sha256", "created_at")}
    else:
        charset = "utf-8"
        if "charset=" in ctype:
            charset = ctype.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        body = data.decode(charset, errors="replace")
        if "html" in ctype or body.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            text, title, tables, hidden = html_to_text(body)
            fmt, meta = "html", {"title": title or None, "tables": tables}
            if hidden:
                meta["hidden_text"] = hidden[:20]
        elif "json" in ctype:
            try:
                text, fmt, meta = _json_text(json.loads(body)), "json", {}
            except json.JSONDecodeError:
                text, fmt, meta = body, "text", {}
        else:
            text, fmt, meta = body, "text", {}
    doc = _doc(url, text, fmt, **meta)
    doc.metadata["url"] = final
    return [doc]
