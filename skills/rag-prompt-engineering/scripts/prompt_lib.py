"""Parse, validate and render rag-vault prompt files (standard library only).

A prompt file lives at ``prompts/<area>/<name>.md`` and looks like::

    ---
    id: <area>.<name>
    title: Human readable title
    area: <area>
    variables: [var_one, var_two]
    ---
    ## ROLE
    ## OBJECTIVE
    ## CONTEXT
    ## INPUTS              ({{var_one}} placeholders)
    ## CONSTRAINTS
    ## EXPECTED OUTPUT     (numbered deliverables)
    ## VALIDATION CRITERIA (checkable list)
    ## EXAMPLE USAGE       (filled values + render command)

``prompt_render.py`` is the command-line front end for this module.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_SECTIONS = [
    "ROLE",
    "OBJECTIVE",
    "CONTEXT",
    "INPUTS",
    "CONSTRAINTS",
    "EXPECTED OUTPUT",
    "VALIDATION CRITERIA",
    "EXAMPLE USAGE",
]
# Sections that make up the prompt you paste into a model. EXAMPLE USAGE is documentation.
PROMPT_SECTIONS = REQUIRED_SECTIONS[:-1]

AREAS = [
    "architecture", "ingestion", "chunking", "embeddings", "vector-database",
    "retrieval", "reranking", "graph-rag", "agentic-rag", "evaluation",
    "optimization", "debugging", "security", "deployment",
]
REQUIRED_KEYS = ["id", "title", "area", "variables"]
OPTIONAL_KEYS = ["version", "tags", "skills", "description"]

VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
ANY_BRACES_RE = re.compile(r"\{\{(.*?)\}\}")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ID_RE = re.compile(r"^[a-z0-9-]+\.[a-z0-9-]+$")
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")


class PromptError(Exception):
    """A prompt file cannot be parsed."""


@dataclass
class Prompt:
    path: Path
    meta: dict
    body: str
    sections: list = field(default_factory=list)  # [(name, text)] in file order

    @property
    def id(self) -> str:
        return str(self.meta.get("id", ""))

    @property
    def title(self) -> str:
        return str(self.meta.get("title", ""))

    @property
    def area(self) -> str:
        return str(self.meta.get("area", ""))

    @property
    def variables(self) -> list:
        v = self.meta.get("variables", [])
        return list(v) if isinstance(v, list) else []

    def section(self, name: str) -> str:
        for n, text in self.sections:
            if n == name:
                return text
        return ""

    def used_variables(self, include_example: bool = False) -> list:
        """Placeholders used in the prompt sections, in first-use order."""
        seen: list = []
        for name, text in self.sections:
            if name == "EXAMPLE USAGE" and not include_example:
                continue
            for m in VAR_RE.finditer(text):
                if m.group(1) not in seen:
                    seen.append(m.group(1))
        return seen

    def summary(self) -> dict:
        return {"id": self.id, "title": self.title, "area": self.area,
                "variables": self.variables, "path": str(self.path)}


# ---------------------------------------------------------------- parsing

def _parse_scalar(value: str):
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_strip_quotes(x.strip()) for x in inner.split(",") if x.strip()]
    return _strip_quotes(value)


def _strip_quotes(s: str) -> str:
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    return s


def parse_frontmatter(text: str) -> tuple:
    """Split ``---`` frontmatter (a small YAML subset) from the body.

    Supports ``key: value``, ``key: [a, b]`` and block lists (``key:`` then
    ``- item`` lines). Returns (meta, body).
    """
    if not text.startswith("---"):
        raise PromptError("missing frontmatter (file must start with ---)")
    lines = text.splitlines()
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        raise PromptError("frontmatter is not closed with ---")
    meta: dict = {}
    current_list_key = None
    for raw in lines[1:end]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        stripped = raw.strip()
        if stripped.startswith("- ") and current_list_key:
            meta[current_list_key].append(_strip_quotes(stripped[2:].strip()))
            continue
        if ":" not in raw:
            raise PromptError(f"bad frontmatter line: {raw!r}")
        key, value = raw.split(":", 1)
        key = key.strip()
        if value.strip() == "":
            meta[key] = []
            current_list_key = key
        else:
            meta[key] = _parse_scalar(value)
            current_list_key = None
    body = "\n".join(lines[end + 1:]).lstrip("\n")
    return meta, body


def split_sections(body: str) -> list:
    """Return [(heading, text)] for every level-2 heading outside code fences."""
    sections: list = []
    name = None
    buf: list = []
    in_fence = False
    for line in body.splitlines():
        if line.strip().startswith("```") or line.strip().startswith("~~~"):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            if name is not None:
                sections.append((name, "\n".join(buf).strip("\n")))
            name = m.group(1).strip().upper()
            buf = []
        elif name is not None:
            buf.append(line)
    if name is not None:
        sections.append((name, "\n".join(buf).strip("\n")))
    return sections


def load_prompt(path: Path) -> Prompt:
    text = Path(path).read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    return Prompt(path=Path(path), meta=meta, body=body, sections=split_sections(body))


# ---------------------------------------------------------------- discovery

def _looks_like_prompt_dir(p: Path) -> bool:
    return p.is_dir() and any(p.glob("*/*.md"))


def find_prompt_dir(explicit: str | None = None, start: Path | None = None) -> Path:
    """Locate the prompt library.

    Order: ``explicit`` (the --dir flag), ``$RAG_VAULT_PROMPTS``, the skill's
    own ``prompts/`` folder (vendored by install_skills.py), ``$RAG_VAULT_HOME/prompts``,
    then ``prompts/`` in any parent folder (the repository root).
    """
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise PromptError(f"prompt directory not found: {p}")
        return p
    env = os.environ.get("RAG_VAULT_PROMPTS")
    if env and _looks_like_prompt_dir(Path(env).expanduser()):
        return Path(env).expanduser().resolve()
    here = (start or Path(__file__)).resolve().parent
    candidates = [here.parent / "prompts"]
    home = os.environ.get("RAG_VAULT_HOME")
    if home:
        candidates.append(Path(home).expanduser() / "prompts")
    candidates += [p / "prompts" for p in here.parents]
    for c in candidates:
        if _looks_like_prompt_dir(c):
            return c.resolve()
    raise PromptError("no prompts/ folder found. Pass --dir, set RAG_VAULT_PROMPTS, "
                      "or run from the rag-vault repository.")


def prompt_files(root: Path) -> list:
    return sorted(p for p in Path(root).glob("*/*.md") if p.name.lower() != "readme.md")


def load_all(root: Path) -> tuple:
    """Load every prompt. Returns (prompts, parse_errors[(path, message)])."""
    prompts, errors = [], []
    for f in prompt_files(root):
        try:
            prompts.append(load_prompt(f))
        except (PromptError, UnicodeDecodeError) as e:
            errors.append((f, str(e)))
    return prompts, errors


def get_prompt(root: Path, prompt_id: str) -> Prompt:
    prompts, _ = load_all(root)
    for p in prompts:
        if p.id == prompt_id:
            return p
    # allow the short name (file stem) when it is unique
    matches = [p for p in prompts if p.path.stem == prompt_id]
    if len(matches) == 1:
        return matches[0]
    near = [p.id for p in prompts if prompt_id.split(".")[-1] in p.id]
    hint = f" Did you mean: {', '.join(near[:5])}?" if near else " Run 'list' to see ids."
    raise PromptError(f"unknown prompt id: {prompt_id}.{hint}")


# ---------------------------------------------------------------- validation

def validate_prompt(p: Prompt, root: Path | None = None) -> list:
    """Return a list of problems (empty list = valid)."""
    problems = []
    for k in REQUIRED_KEYS:
        if k not in p.meta or p.meta[k] in ("", None):
            problems.append(f"frontmatter: missing '{k}'")
    for k in p.meta:
        if k not in REQUIRED_KEYS + OPTIONAL_KEYS:
            problems.append(f"frontmatter: unknown key '{k}'")
    if "variables" in p.meta and not isinstance(p.meta["variables"], list):
        problems.append("frontmatter: 'variables' must be a list, e.g. [a, b]")
    if p.id and not ID_RE.match(p.id):
        problems.append(f"frontmatter: id '{p.id}' must look like <area>.<kebab-name>")
    if p.area and p.area not in AREAS:
        problems.append(f"frontmatter: area '{p.area}' is not one of {', '.join(AREAS)}")
    if p.id and p.area:
        expected = f"{p.area}.{p.path.stem}"
        if p.id != expected:
            problems.append(f"frontmatter: id '{p.id}' should be '{expected}' (area + file name)")
    if p.area and p.path.parent.name != p.area:
        problems.append(f"file is in folder '{p.path.parent.name}' but area is '{p.area}'")

    names = [n for n, _ in p.sections]
    missing = [s for s in REQUIRED_SECTIONS if s not in names]
    if missing:
        problems.append(f"sections: missing {', '.join(missing)}")
    extra = [n for n in names if n not in REQUIRED_SECTIONS]
    if extra:
        problems.append(f"sections: unexpected {', '.join(extra)}")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        problems.append(f"sections: duplicated {', '.join(dupes)}")
    ordered = [n for n in names if n in REQUIRED_SECTIONS]
    if not missing and not dupes and ordered != REQUIRED_SECTIONS:
        problems.append("sections: out of order; expected " + " > ".join(REQUIRED_SECTIONS))
    for n, text in p.sections:
        if n in REQUIRED_SECTIONS and not text.strip():
            problems.append(f"sections: {n} is empty")

    declared = p.variables
    for v in declared:
        if not NAME_RE.match(str(v)):
            problems.append(f"variables: '{v}' must be snake_case")
    dup_vars = sorted({v for v in declared if declared.count(v) > 1})
    if dup_vars:
        problems.append(f"variables: declared twice: {', '.join(dup_vars)}")
    used = p.used_variables()
    unused = [v for v in declared if v not in used]
    undeclared = [v for v in used if v not in declared]
    if unused:
        problems.append(f"variables: declared but never used: {', '.join(unused)}")
    if undeclared:
        problems.append(f"variables: used but not declared: {', '.join(undeclared)}")
    inputs = p.section("INPUTS")
    not_in_inputs = [v for v in declared if v in used and not re.search(
        r"\{\{\s*" + re.escape(str(v)) + r"\s*\}\}", inputs)]
    if inputs and not_in_inputs:
        problems.append(f"variables: not shown in INPUTS: {', '.join(not_in_inputs)}")
    for n, text in p.sections:
        if n == "EXAMPLE USAGE":
            continue
        for m in ANY_BRACES_RE.finditer(text):
            if not VAR_RE.fullmatch(m.group(0)):
                problems.append(f"{n}: malformed placeholder {m.group(0)!r}")

    out = p.section("EXPECTED OUTPUT")
    if out and not re.search(r"^\s*1[.)]\s", out, re.M):
        problems.append("EXPECTED OUTPUT: needs a numbered list of deliverables")
    val = p.section("VALIDATION CRITERIA")
    if val and not re.search(r"^\s*(?:[-*]|\d+[.)])\s", val, re.M):
        problems.append("VALIDATION CRITERIA: needs a list of checkable criteria")
    ex = p.section("EXAMPLE USAGE")
    if ex and p.id and f"render {p.id}" not in ex:
        problems.append(f"EXAMPLE USAGE: show the command 'prompt_render.py render {p.id} ...'")
    if ex and declared:
        missing_ex = [v for v in declared if not re.search(rf"\b{re.escape(str(v))}\b", ex)]
        if missing_ex:
            problems.append(f"EXAMPLE USAGE: no example value for {', '.join(missing_ex)}")
    return problems


def check_library(root: Path) -> dict:
    """Validate every prompt. Returns {"count", "problems": {path: [..]}, "ids"}."""
    prompts, errors = load_all(root)
    problems: dict = {}
    for path, msg in errors:
        problems.setdefault(str(path), []).append(msg)
    seen: dict = {}
    for p in prompts:
        issues = validate_prompt(p, root)
        if p.id:
            if p.id in seen:
                issues.append(f"duplicate id '{p.id}' (also in {seen[p.id]})")
            else:
                seen[p.id] = str(p.path)
        if issues:
            problems[str(p.path)] = issues
    return {"root": str(root), "count": len(prompts) + len(errors),
            "valid": len(prompts) + len(errors) - len(problems),
            "problems": problems, "ids": sorted(seen)}


# ---------------------------------------------------------------- rendering

def parse_var_args(pairs: list) -> dict:
    """Turn ["k=v", ...] into a dict. Raises PromptError on a bad pair."""
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise PromptError(f"--var expects key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        k = k.strip()
        if not NAME_RE.match(k):
            raise PromptError(f"bad variable name {k!r} (use snake_case)")
        out[k] = v
    return out


def load_vars_file(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PromptError(f"{path}: expected a JSON object of variable -> value")
    return {str(k): (v if isinstance(v, str) else json.dumps(v)) for k, v in data.items()}


def render_prompt(p: Prompt, values: dict, include_example: bool = False,
                  include_title: bool = True) -> tuple:
    """Fill placeholders. Returns (text, missing_vars, unknown_vars).

    Missing variables are left as ``{{name}}`` so the gap is visible.
    """
    wanted = PROMPT_SECTIONS + (["EXAMPLE USAGE"] if include_example else [])
    parts = []
    if include_title and p.title:
        parts.append(f"# {p.title}")
    for name, text in p.sections:
        if name in wanted:
            parts.append(f"## {name}\n{text}".rstrip())
    raw = "\n\n".join(parts) + "\n"
    missing = [v for v in p.used_variables(include_example) if v not in values]

    def sub(m: re.Match) -> str:
        key = m.group(1)
        return str(values[key]) if key in values else m.group(0)

    # one pass only: a value that itself contains {{x}} is never expanded again
    text = VAR_RE.sub(sub, raw)
    unknown = [k for k in values if k not in p.variables]
    return text, missing, unknown
