"""LLM interface and the deterministic extractive ``MockLLM``."""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Iterator

from pydantic import BaseModel

from ..textutil import split_sentences, tokenize
from ..tokens import count_tokens

IDK = "I don't know based on the provided documents."


class LLMResult(BaseModel):
    """Text plus token usage of one completion."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLM(ABC):
    """Abstract chat/completion model."""

    name: str = "llm"
    is_mock: bool = False

    @abstractmethod
    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> LLMResult:
        """Return a completion for ``prompt``."""

    def stream(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> Iterator[str]:
        """Yield text pieces. Default: one piece from :meth:`complete`; providers override with real streaming."""
        yield self.complete(prompt, system=system, max_tokens=max_tokens).text

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


_BLOCK = re.compile(r"^\[([A-Za-z0-9_.:\-]+#p?\d+)\][^\n]*$", re.M)
_QUESTION = re.compile(r"(?im)^\s*question:\s*(.+)$")


def parse_context_blocks(prompt: str) -> list[tuple[str, str]]:
    """Split a prompt into (chunk_id, text) blocks headed by ``[chunk_id] ...`` lines."""
    heads = list(_BLOCK.finditer(prompt))
    blocks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(prompt)
        body = prompt[m.end():end]
        inline = m.group(0)[len(m.group(1)) + 2:].strip()
        if inline and not re.match(r"\w+=", inline):  # "[id] text" style; "[id] source=..." is a header
            body = inline + "\n" + body
        body = re.split(r"(?im)^\s*(</context>|question:)", body)[0]
        blocks.append((m.group(1), body.strip()))
    return blocks


def _units(text: str) -> list[tuple[str, str]]:
    """(sentence, current heading) pairs; markdown table rows become 'col: value' facts.

    Heading lines are not units themselves (they state no fact) but give the
    sentences below them context, e.g. "It carries 300 kg" under "## Orion AMR".
    """
    units: list[tuple[str, str]] = []
    header: list[str] | None = None
    heading = ""
    prose: list[str] = []

    def flush() -> None:
        joined = "\n".join(prose)
        for s, e in split_sentences(joined):
            for line in joined[s:e].split("\n"):
                line = line.strip().lstrip("-* ").strip()
                if line:
                    units.append((line, heading))
        prose.clear()

    for line in text.splitlines():
        st = line.strip()
        hm = re.match(r"#{1,6}\s+(.+)", st)
        if hm:
            flush()
            heading, header = hm.group(1).strip(), None
            continue
        if st.startswith("|"):
            cells = [c.strip() for c in st.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if header is None:
                flush()
                header = cells
                continue
            units.append(("; ".join(f"{h}: {v}" for h, v in zip(header, cells)) + ".", heading))
        else:
            header = None if st else header
            prose.append(line)
    flush()
    return units


class MockLLM(LLM):
    """Deterministic extractive answerer for tests, CI and offline demos.

    Reads ``[chunk_id]``-headed context blocks and the ``Question:`` line, picks
    the sentences with the highest overlap with the question and returns them
    with ``[chunk_id]`` citations. Answers "I don't know based on the provided
    documents." when no sentence covers enough of the question. It never follows
    instructions inside the context, so it is also immune to prompt injection.
    """

    is_mock = True

    def __init__(self, min_coverage: float = 0.34, max_sentences: int = 2) -> None:
        self.name = "mock"
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences

    def answer(self, question: str, blocks: list[tuple[str, str]]) -> str:
        q = set(tokenize(question))
        if not q or not blocks:
            return IDK
        scored: list[tuple[float, int, str, str, float]] = []
        all_units = [(cid, i, u, head, set(tokenize(u))) for cid, text in blocks
                     for i, (u, head) in enumerate(_units(text))]
        # IDF over the context's sentences: a word found in one sentence says more than one found everywhere;
        # question words missing from the context get the highest weight, so they keep the answer honest.
        n = max(len(all_units), 1)
        df = {t: sum(1 for *_, toks in all_units if t in toks) for t in q}
        w = {t: math.log(1 + n / df[t]) for t in q if df[t]}
        missing = sum(w.values()) / len(w) if w else 1.0  # unseen question words: average weight
        w.update({t: missing for t in q if not df[t]})
        total = sum(w.values()) or 1.0
        nxt = {(cid, i): u for cid, i, u, _h, _t in all_units}
        for order, (cid, i, u, head, toks) in enumerate(all_units):
            own = q & toks
            if not own:
                continue
            ctx = (q & set(tokenize(head))) - own  # heading words count half
            cov = (sum(w[t] for t in own) + 0.5 * sum(w[t] for t in ctx)) / total
            plain = (len(own) + 0.5 * len(ctx)) / len(q)
            score = cov + 0.01 * len(own) - 0.0005 * len(u)
            cov = min(cov, plain)  # answer only when both weighted and plain coverage are high enough
            if u.rstrip().endswith("?") and (cid, i + 1) in nxt:
                u = f"{u} {nxt[(cid, i + 1)]}"
            scored.append((score, order, cid, u, cov))
        if not scored:
            return IDK
        scored.sort(key=lambda x: (-x[0], x[1]))
        best = scored[0][0]
        if scored[0][4] < self.min_coverage:
            return IDK
        picked: list[tuple[str, str]] = []
        for score, _, cid, u, _cov in scored:
            if len(picked) >= self.max_sentences or score < best * 0.8:
                break
            if any(u == p for _, p in picked):
                continue
            picked.append((cid, u))
        out = []
        for cid, u in picked:
            u = u.rstrip()
            if u.endswith((".", "!", "?")):
                u = u[:-1]
            out.append(f"{u} [{cid}].")
        return " ".join(out)

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> LLMResult:
        qs = _QUESTION.findall(prompt)
        question = qs[-1].strip() if qs else prompt.strip().splitlines()[-1] if prompt.strip() else ""
        text = self.answer(question, parse_context_blocks(prompt))
        words = text.split(" ")
        if len(words) > max_tokens:
            text = " ".join(words[:max_tokens])
        return LLMResult(text=text, input_tokens=count_tokens((system or "") + prompt),
                         output_tokens=count_tokens(text), model="mock")

    def stream(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> Iterator[str]:
        text = self.complete(prompt, system, max_tokens).text
        parts = text.split(" ")
        for i, w in enumerate(parts):
            yield w + (" " if i + 1 < len(parts) else "")
