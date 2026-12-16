"""Entity and relation extraction for Graph RAG.

Heuristic mode (default, offline): entities are capitalised spans (with company
suffixes like "Inc."), relations come from sentence patterns such as
"X is the CEO of Y", "X works at Y", "X acquired Y", "X is located in Y",
"X depends on Y", "X reports to Y". Pass a real ``llm`` to extract with the
ENTITY/RELATION prompts instead (falls back to the heuristic if it returns nothing).
"""
from __future__ import annotations

import re
from typing import Any, Callable

from ..models import Entity, Relation
from ..prompts import ENTITY_PROMPT, RELATION_PROMPT, render
from ..textutil import STOPWORDS, split_sentences

_CORP = r"(?:\s+(?:Inc|Ltd|LLC|Corp|Co|GmbH|PLC|AG|SA)\.?)"
_SPAN = re.compile(r"\b[A-Z][A-Za-z0-9&\-]*(?:\s+(?:[A-Z0-9][A-Za-z0-9&\-]*))*" + _CORP + "?")
ROLE_WORDS = {"ceo", "cto", "cfo", "coo", "cio", "ciso", "vp", "svp", "evp", "founder", "cofounder",
              "president", "chair", "chairman", "chairwoman", "director", "head", "lead", "manager", "owner"}
GENERIC = {"the", "a", "an", "this", "that", "these", "those", "it", "its", "our", "we", "they", "all", "each",
           "every", "if", "when", "where", "who", "what", "which", "how", "why", "in", "on", "at", "for", "to",
           "and", "or", "but", "no", "not", "yes", "note", "section", "table", "figure", "step", "see", "use",
           "please", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
           "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december", "customers", "returns", "refunds", "annual", "monthly", "standard", "effective"}
ORG_SUFFIX = {"robotics", "sensors", "inc", "inc.", "ltd", "llc", "corp", "corporation", "company", "co", "group",
              "labs", "systems", "technologies", "software", "bank", "university", "gmbh", "plc", "partners",
              "solutions", "industries", "holdings", "foundation", "institute", "agency", "ministry"}
PRODUCT_HINT = {"module", "console", "picker", "amr", "controller", "platform", "service", "app", "api", "sdk",
                "robot", "engine", "server"}


def guess_type(name: str) -> str:
    """Rough entity type from the name alone: organization, product, person or entity."""
    words = name.replace(".", "").split()
    low = [w.lower() for w in words]
    if low and (low[-1] in ORG_SUFFIX or low[-1].rstrip(".") in ORG_SUFFIX):
        return "organization"
    if any(w in PRODUCT_HINT for w in low) or any(any(ch.isdigit() for ch in w) for w in words):
        return "product"
    if 2 <= len(words) <= 3 and all(w[:1].isupper() and w[1:].islower() and w.isalpha() for w in words):
        return "person"
    return "entity"


def _clean_span(span: str) -> str:
    words = span.split()
    while words and (words[0].lower() in GENERIC or words[0].lower() in ROLE_WORDS):
        words = words[1:]
    while words and words[-1].lower() in GENERIC:
        words = words[:-1]
    return " ".join(words)


def _heuristic_entities(text: str) -> list[Entity]:
    seen: dict[str, Entity] = {}
    for m in _SPAN.finditer(text):
        name = _clean_span(m.group(0).strip())
        if not name or len(name) < 2:
            continue
        low = name.lower()
        if low in STOPWORDS or low in GENERIC or low in ROLE_WORDS or name.isdigit():
            continue
        if " " not in name and (name.isupper() and len(name) <= 4 and low in ROLE_WORDS):
            continue
        if name not in seen:
            start = text.find(name, m.start())
            seen[name] = Entity(name=name, type=guess_type(name), start=start, end=start + len(name))
    return list(seen.values())


def _llm_lines(llm: Any, prompt: str) -> list[list[str]]:
    text = llm.complete(prompt, max_tokens=800).text
    return [[p.strip() for p in ln.strip("-* ").split("|")] for ln in text.splitlines() if "|" in ln]


def _real_llm(llm: Any) -> bool:
    return llm is not None and not getattr(llm, "is_mock", False)


def extract_entities(text: str, llm: Any = None) -> list[Entity]:
    """Named entities in ``text`` (people, organisations, products, places), unique by name."""
    if _real_llm(llm):
        ents = [Entity(name=p[0], type=(p[1].lower() if len(p) > 1 and p[1] else "entity"))
                for p in _llm_lines(llm, render(ENTITY_PROMPT, text=text)) if p and p[0]]
        if ents:
            return list({e.name: e for e in ents}.values())
    return _heuristic_entities(text)


def _role_relation(m: re.Match[str]) -> str:
    role = re.sub(r"[^a-z0-9]+", "_", m.group("role").lower()).strip("_")
    return f"{role}_of"


# (middle pattern between subject and object, relation name or builder)
PATTERNS: list[tuple[str, str | Callable[[re.Match[str]], str]]] = [
    (r"is\s+(?:the\s+|a\s+|an\s+)?(?:co-?)?(?P<role>CEO|CTO|CFO|COO|CIO|CISO|founder|co-?founder|president|"
     r"chair(?:man|woman|person)?|director|owner|head\s+of\s+[a-z ]+?|[a-z]+\s+lead)\s+(?:of|at)", _role_relation),
    (r"(?:works|worked|is\s+employed)\s+(?:at|for)", "works_at"),
    (r"(?:acquired|bought|purchased)", "acquired"),
    (r"(?:is|was)\s+acquired\s+by", "acquired_by"),
    (r"(?:is|are)\s+(?:located|based|headquartered)\s+in", "located_in"),
    (r"(?:depends|relies)\s+on", "depends_on"),
    (r"reports\s+to", "reports_to"),
    (r"(?:founded|co-?founded|created)", "founded"),
    (r"(?:owns)", "owns"),
    (r"(?:is\s+)?(?:a\s+)?subsidiary\s+of", "subsidiary_of"),
    (r"(?:is\s+)?part\s+of", "part_of"),
    (r"(?:partners|partnered)\s+with", "partners_with"),
    (r"(?:uses|integrates\s+with)", "uses"),
    (r"(?:is\s+)?(?:manufactured|made|produced|built)\s+by", "made_by"),
    (r"(?:manufactures|makes|produces|builds)", "makes"),
    (r"(?:supplies|sells\s+to)", "supplies"),
]


def _heuristic_relations(text: str, entities: list[Entity]) -> list[Relation]:
    names = sorted({e.name for e in entities}, key=len, reverse=True)
    if len(names) < 1:
        return []
    alts = "|".join(re.escape(n) for n in names)
    out: list[Relation] = []
    seen: set[tuple[str, str, str]] = set()
    for s, e in split_sentences(text):
        sent = text[s:e]
        for middle, rel in PATTERNS:
            rx = re.compile(rf"(?<![\w-])(?:[Tt]he\s+)?(?P<s>{alts})\s+{middle}\s+(?:the\s+)?(?P<o>{alts})(?![\w-])")
            for m in rx.finditer(sent):
                name = rel(m) if callable(rel) else rel
                src, dst = m.group("s"), m.group("o")
                if src == dst:
                    continue
                key = (src, name, dst)
                if key not in seen:
                    seen.add(key)
                    out.append(Relation(source=src, relation=name, target=dst, evidence=sent.strip()))
    return out


def extract_relations(text: str, entities: list[Entity] | list[str] | None = None, llm: Any = None) -> list[Relation]:
    """Relations between ``entities`` stated in ``text`` (entities are extracted when not given)."""
    ents = [e if isinstance(e, Entity) else Entity(name=str(e)) for e in (entities or extract_entities(text, llm))]
    if _real_llm(llm):
        rels = [Relation(source=p[0], relation=re.sub(r"\W+", "_", p[1].lower()).strip("_"), target=p[2])
                for p in _llm_lines(llm, render(RELATION_PROMPT, entities=", ".join(e.name for e in ents),
                                                text=text)) if len(p) >= 3 and all(p[:3])]
        if rels:
            return rels
    return _heuristic_relations(text, ents)


def type_from_relation(relation: str, role: str) -> str | None:
    """Entity type implied by being the ``role`` ("source"/"target") of ``relation``."""
    if relation.endswith("_of") and relation not in ("part_of", "subsidiary_of"):
        return "person" if role == "source" else "organization"
    table = {"works_at": ("person", "organization"), "reports_to": ("person", "person"),
             "located_in": (None, "location"), "acquired": ("organization", "organization"),
             "acquired_by": ("organization", "organization"), "subsidiary_of": ("organization", "organization")}
    pair = table.get(relation)
    if not pair:
        return None
    return pair[0] if role == "source" else pair[1]
