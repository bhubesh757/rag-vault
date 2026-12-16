"""Shared helpers for the rag-vault unit tests.

Importing this module puts ``shared/`` on ``sys.path`` so ``import ragkit``
works from a fresh clone without ``pip install -e shared/``.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterable
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "shared"
SKILLS = ROOT / "skills"
PROMPTS = ROOT / "prompts"
SAMPLE_CORPUS = SHARED / "sample_corpus"

if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

os.environ.setdefault("RAGKIT_LOG_LEVEL", "ERROR")
os.environ.setdefault("RAGKIT_OFFLINE", "1")  # never download tiktoken encodings in tests


def bad_input_errors() -> tuple:
    """Exceptions accepted for bad arguments: ValueError/KeyError or ragkit's own RagkitError
    (ragkit raises ConfigError, a RagkitError, for invalid options)."""
    from ragkit.errors import RagkitError
    return (ValueError, KeyError, RagkitError)


def has(mod: str) -> bool:
    """True when an optional module can be imported (without importing it)."""
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


class TempDirTestCase(unittest.TestCase):
    """TestCase with ``self.tmp`` (a Path) that is removed afterwards."""

    def setUp(self) -> None:
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="ragvault-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, name: str, text: str) -> Path:
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p


@contextlib.contextmanager
def temp_dir():
    d = Path(tempfile.mkdtemp(prefix="ragvault-test-"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------- normalisers
# The contract fixes names and return *shapes* only loosely; these helpers read
# the documented values out of the plausible shapes so the assertions stay real.

def attr(obj: Any, *names: str, default: Any = None) -> Any:
    """First attribute or dict key among ``names`` that exists on ``obj``."""
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if not isinstance(obj, dict) and hasattr(obj, n):
            return getattr(obj, n)
    return default


def pick(d: Any, *keys: str) -> Any:
    """Like attr() but raises AssertionError naming the keys when none exist."""
    sentinel = object()
    v = attr(d, *keys, default=sentinel)
    if v is sentinel:
        have = list(d.keys()) if isinstance(d, dict) else [a for a in dir(d) if not a.startswith("_")]
        raise AssertionError(f"none of {keys} found; have {have}")
    return v


def strings_in(obj: Any) -> set[str]:
    """Every string anywhere inside a nested structure (dicts, lists, models)."""
    out: set[str] = set()
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, str):
            out.add(o)
        elif isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif hasattr(o, "model_dump"):
            stack.append(o.model_dump())
        elif hasattr(o, "__dict__"):
            stack.append(vars(o))
    return out


def num(x: Any, *prefer: str) -> float:
    """A float out of a number, or a dict/model whose preferred key holds one."""
    if isinstance(x, (int, float)):
        return float(x)
    d = x.model_dump() if hasattr(x, "model_dump") else (x if isinstance(x, dict) else vars(x))
    for k in prefer:
        if k in d and isinstance(d[k], (int, float)):
            return float(d[k])
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    raise AssertionError(f"no number in {x!r}")


def name_of(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, (tuple, list)):
        return str(x[0])
    return str(attr(x, "name", "text", "id", "label"))


def hit_id(h: Any) -> str:
    """Chunk id from a SearchHit, a Chunk, a (id, score) tuple or a bare id."""
    if isinstance(h, str):
        return h
    if isinstance(h, (tuple, list)):
        return hit_id(h[0])
    ch = attr(h, "chunk")
    if ch is not None:
        return ch.id
    return attr(h, "id", "chunk_id")


def source_of(x: Any) -> str:
    if isinstance(x, str):
        return x
    return str(attr(x, "source", "path", "id"))


def doc_text(docs: Iterable[Any]) -> str:
    return "\n".join(d.text for d in docs)


# ------------------------------------------------------------------ PDF bytes

def minimal_pdf(lines: list[str]) -> bytes:
    """A tiny, valid one-page PDF with real text (Helvetica), no deps."""
    content = "BT /F1 12 Tf 72 720 Td 14 TL " + " ".join(f"({l}) Tj T*" for l in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{o}\nendobj\n".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for o in offsets:
        out.write(f"{o:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


# ------------------------------------------------------- fake HTTP (urllib)

class FakeHTTPResponse:
    def __init__(self, payload: Any, status: int = 200, lines: list[bytes] | None = None):
        self._body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.status = self.code = status
        self.headers = {"Content-Type": "application/json"}
        self._lines = lines

    def read(self, *a):
        return self._body

    def getcode(self):
        return self.status

    def __iter__(self):
        return iter(self._lines if self._lines is not None else self._body.splitlines(True))

    def readline(self):
        return b""

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class UrlopenRecorder:
    """Patches urllib.request.urlopen (and any module-level ``urlopen`` alias
    in ``modules``) and records each request: url, headers (lower-case), json body."""

    def __init__(self, payload_for, modules=()):
        self.payload_for = payload_for  # callable(url, body) -> payload
        self.modules = modules
        self.calls: list[dict] = []
        self._patches: list = []

    def _fake(self, req, *a, **kw):
        if isinstance(req, str):
            url, headers, data = req, {}, kw.get("data") or (a[0] if a else None)
        else:
            url = req.full_url
            headers = {k.lower(): v for k, v in req.header_items()}
            data = req.data
        body = None
        if data:
            try:
                body = json.loads(data.decode() if isinstance(data, bytes) else data)
            except ValueError:
                body = data
        self.calls.append({"url": url, "headers": headers, "body": body})
        return FakeHTTPResponse(self.payload_for(url, body))

    def __enter__(self):
        import urllib.request
        self._patches.append(mock.patch.object(urllib.request, "urlopen", side_effect=self._fake))
        for m in self.modules:
            if hasattr(m, "urlopen"):
                self._patches.append(mock.patch.object(m, "urlopen", side_effect=self._fake))
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in reversed(self._patches):
            p.stop()
        return False


# ---------------------------------------------------------------- corpus

FACTS_CORPUS = {
    "refunds.md": "# Refund policy\n\nNorthwind Robotics accepts refunds within 30 days of purchase. "
                  "Refunds are paid back to the original payment method within 5 business days.\n\n"
                  "## Exceptions\n\nCustom-built robots are not refundable.\n",
    "security.md": "# Security policy\n\nAll laptops must use full-disk encryption. "
                   "Passwords must be at least 14 characters long and rotated every 180 days.\n",
    "products.md": "# Products\n\nThe Northwind X2 is a warehouse robot that lifts 300 kg. "
                   "The Northwind Mini is a desktop robot arm for education.\n",
}


def write_corpus(dirpath: Path, files: dict[str, str] = FACTS_CORPUS) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (dirpath / n).write_text(t, encoding="utf-8")
    return dirpath


def make_chunk(cid: str, text: str, doc_id: str | None = None, index: int = 0, **meta):
    from ragkit.models import Chunk
    return Chunk(id=cid, doc_id=doc_id or cid.split("#")[0], text=text, index=index,
                 start=0, end=len(text), metadata=meta)


def make_hit(cid: str, text: str, score: float = 1.0, retriever: str = "dense", rank: int = 0, **meta):
    from ragkit.models import SearchHit
    return SearchHit(chunk=make_chunk(cid, text, **meta), score=score, retriever=retriever, rank=rank)


