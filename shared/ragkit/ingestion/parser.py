"""Structure parsing: split document text into headings, paragraphs, lists, tables and code blocks.

Works on the markdown-ish text every loader produces (HTML and DOCX headings become
``#`` lines, tables become pipe rows).
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import Document

SectionKind = Literal["heading", "paragraph", "list", "table", "code"]

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_SETEXT = re.compile(r"^(=+|-+)\s*$")
_LIST = re.compile(r"^\s*([-*+]|\d+[.)])\s+")


class Section(BaseModel):
    """A structural block of a document."""

    kind: SectionKind
    text: str
    start: int
    end: int
    level: int = 0
    heading_path: list[str] = Field(default_factory=list)
    language: str | None = None


def parse_structure(doc: Document | str) -> list[Section]:
    """Return the ordered list of sections, each with offsets and its heading path."""
    text = doc.text if isinstance(doc, Document) else doc
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    i = 0

    def heading_path() -> list[str]:
        return [h for _, h in path]

    def add(kind: SectionKind, a: int, b: int, **kw: Any) -> None:
        start = offsets[a]
        end = offsets[b - 1] + len(lines[b - 1])
        body = text[start:end]
        if body.strip():
            sections.append(Section(kind=kind, text=body.strip("\n"), start=start, end=end,
                                    heading_path=heading_path(), **kw))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            lang = stripped[3:].strip() or None
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence):
                j += 1
            add("code", i, min(j + 1, len(lines)), language=lang)
            i = j + 1
            continue
        m = _HEADING.match(stripped)
        setext = i + 1 < len(lines) and _SETEXT.match(lines[i + 1].strip() or "x") and not _LIST.match(line) \
            and not stripped.startswith("|")
        if m or setext:
            level = len(m.group(1)) if m else (1 if lines[i + 1].strip().startswith("=") else 2)
            title = (m.group(2) if m else stripped).strip().strip("#").strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            end_line = i + 1 if m else i + 2
            add("heading", i, end_line, level=level)
            i = end_line
            continue
        if stripped.startswith("|"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            add("table", i, j)
            i = j
            continue
        if _LIST.match(line):
            j = i
            while j < len(lines) and lines[j].strip() and (_LIST.match(lines[j]) or lines[j].startswith((" ", "\t"))):
                j += 1
            add("list", i, max(j, i + 1))
            i = max(j, i + 1)
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(("|", "```", "#")) \
                and not (j > i and _LIST.match(lines[j])):
            j += 1
        add("paragraph", i, max(j, i + 1))
        i = max(j, i + 1)
    return sections


def _parse_pipe_table(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def extract_tables(doc: Document) -> list[list[list[str]]]:
    """Tables as lists of rows (first row = header): loader-provided tables, else markdown pipe tables."""
    meta_tables = doc.metadata.get("tables")
    if meta_tables:
        return [t for t in meta_tables if t]
    return [rows for s in parse_structure(doc) if s.kind == "table" for rows in [_parse_pipe_table(s.text)] if rows]


def outline(doc: Document) -> list[str]:
    """Indented heading outline."""
    return ["  " * (s.level - 1) + s.text.lstrip("#").strip() for s in parse_structure(doc) if s.kind == "heading"]
