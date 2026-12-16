#!/usr/bin/env python3
"""List, show, render and validate the rag-vault prompt library.

Standard library only; it does not need ragkit. Prompts are found in --dir,
else $RAG_VAULT_PROMPTS, else the skill's own prompts/ folder (copied in by
install_skills.py), else $RAG_VAULT_HOME/prompts, else prompts/ at the
repository root.

Usage:
    python3 scripts/prompt_render.py list
    python3 scripts/prompt_render.py list --area retrieval --json
    python3 scripts/prompt_render.py show architecture.design-rag-system
    python3 scripts/prompt_render.py render architecture.design-rag-system \\
        --var document_count=50000 --var document_formats="pdf, docx" \\
        --var queries_per_day=20000 --var cloud_provider=AWS \\
        --var vector_database=undecided --var llm_provider="Azure OpenAI" --strict
    python3 scripts/prompt_render.py render retrieval.implement-hybrid-search --vars vars.json --out prompt.md
    python3 scripts/prompt_render.py check

Exit codes: 0 ok, 1 check found problems, 2 bad input (unknown id, missing
variables with --strict, bad --var), 3 is not used (no optional dependencies).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_lib import (  # noqa: E402
    AREAS, PromptError, check_library, find_prompt_dir, get_prompt, load_all,
    load_vars_file, parse_var_args, render_prompt,
)


def cmd_list(root: Path, args) -> int:
    prompts, errors = load_all(root)
    if args.area:
        if args.area not in AREAS:
            print(f"unknown area {args.area!r}; one of: {', '.join(AREAS)}", file=sys.stderr)
            return 2
        prompts = [p for p in prompts if p.area == args.area]
    prompts.sort(key=lambda p: (AREAS.index(p.area) if p.area in AREAS else 99, p.id))
    if args.json:
        print(json.dumps([p.summary() for p in prompts], indent=2))
        return 0
    if not prompts:
        print("no prompts found" + (f" in area {args.area}" if args.area else ""))
        return 0
    width = max(len(p.id) for p in prompts)
    for p in prompts:
        print(f"{p.id:<{width}}  {p.title}")
    print(f"\n{len(prompts)} prompts in {root}")
    for path, msg in errors:
        print(f"warning: could not parse {path}: {msg}", file=sys.stderr)
    return 0


def cmd_show(root: Path, args) -> int:
    p = get_prompt(root, args.id)
    if args.json:
        print(json.dumps({**p.summary(), "sections": dict(p.sections)}, indent=2))
    else:
        print(p.path.read_text(encoding="utf-8"), end="")
    return 0


def cmd_render(root: Path, args) -> int:
    p = get_prompt(root, args.id)
    values = {}
    if args.vars:
        values.update(load_vars_file(args.vars))
    values.update(parse_var_args(args.var))
    text, missing, unknown = render_prompt(p, values, include_example=args.include_example,
                                           include_title=not args.no_title)
    if unknown:
        print(f"warning: {p.id} does not declare: {', '.join(unknown)} "
              f"(declared: {', '.join(p.variables) or 'none'})", file=sys.stderr)
    if missing:
        msg = f"missing variables for {p.id}: {', '.join(missing)}"
        if args.strict:
            print("error: " + msg, file=sys.stderr)
            print("pass them with --var name=value or --vars file.json", file=sys.stderr)
            return 2
        print("warning: " + msg + " (left as {{name}}; use --strict to fail)", file=sys.stderr)
    if args.strict and unknown:
        print("error: unknown variables with --strict", file=sys.stderr)
        return 2
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text)} chars)", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def cmd_check(root: Path, args) -> int:
    report = check_library(root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for path, issues in sorted(report["problems"].items()):
            rel = Path(path)
            try:
                rel = rel.relative_to(root.parent)
            except ValueError:
                pass
            print(f"FAIL {rel}")
            for i in issues:
                print(f"     - {i}")
        status = "OK" if not report["problems"] else "PROBLEMS"
        print(f"{status}: {report['valid']}/{report['count']} prompts valid in {root}")
    if report["count"] == 0:
        print("no prompts found", file=sys.stderr)
        return 1
    return 1 if report["problems"] else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="prompt_render.py",
        description=__doc__.split("\n\n")[0],
        epilog=__doc__.split("Usage:", 1)[1] if "Usage:" in __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="prompt library folder (default: auto-detect)")
    # --dir is accepted before or after the sub-command
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", default=argparse.SUPPRESS, help="prompt library folder")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("list", parents=[common], help="list prompts")
    s.add_argument("--area", help=f"only this area ({', '.join(AREAS)})")
    s.add_argument("--json", action="store_true", help="machine-readable output")

    s = sub.add_parser("show", parents=[common], help="print a prompt file as written")
    s.add_argument("id", help="prompt id, e.g. retrieval.implement-hybrid-search")
    s.add_argument("--json", action="store_true", help="metadata and sections as JSON")

    s = sub.add_parser("render", parents=[common], help="fill {{variables}} and print the prompt to paste")
    s.add_argument("id", help="prompt id, e.g. architecture.design-rag-system")
    s.add_argument("--var", action="append", default=[], metavar="NAME=VALUE",
                   help="variable value (repeatable)")
    s.add_argument("--vars", metavar="FILE.json", help="JSON object of variable values; --var wins")
    s.add_argument("--strict", action="store_true",
                   help="exit 2 if a variable is missing or unknown")
    s.add_argument("--include-example", action="store_true",
                   help="keep the EXAMPLE USAGE section in the output")
    s.add_argument("--no-title", action="store_true", help="omit the '# title' line")
    s.add_argument("--out", help="write to this file instead of stdout")

    s = sub.add_parser("check", parents=[common], help="validate every prompt (sections, frontmatter, variables, ids)")
    s.add_argument("--json", action="store_true", help="machine-readable report")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = find_prompt_dir(args.dir)
        handler = {"list": cmd_list, "show": cmd_show, "render": cmd_render,
                   "check": cmd_check}[args.command]
        return handler(root, args)
    except PromptError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
