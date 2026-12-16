# Codex and ChatGPT adapter

Claude Skills and ChatGPT/Codex do not share a format. Claude Code discovers
`skills/<name>/SKILL.md` by its frontmatter and loads it when the description
matches the task. Codex reads `AGENTS.md`; ChatGPT reads project or GPT
instructions and uploaded files. Neither loads a Claude skill folder by itself.

This adapter does not convert or duplicate the skills. It wraps the shared
parts that every agent can use:

| Shared part | Where | How a Codex/ChatGPT agent uses it |
|---|---|---|
| Skill instructions | `skills/<skill>/SKILL.md` | Read as plain Markdown instructions |
| Python tools | `skills/<skill>/scripts/*.py` | Run from the skill folder (`--mock` needs no key) |
| Prompt library | `prompts/<area>/*.md` | Render with `prompt_render.py`, paste or follow |
| Library | `shared/ragkit/` | Import in generated code |
| Repository rules | `AGENTS.md` | Read automatically by Codex |

## Files

| File | Purpose |
|---|---|
| `SKILLS.md` | Generated table: skill -> SKILL.md, tools, prompts, plus each skill's "when to use" description |
| `skills_index.json` | The same index as JSON, for tools and scripts |
| `build_codex_index.py` | Regenerates both from `skills/*/SKILL.md` frontmatter, the tools on disk and prompt frontmatter |
| `chatgpt-instructions.md` | Text to paste into a ChatGPT project or custom GPT |
| `prompts/rag-skill.md` | Codex CLI custom prompt: apply one rag-vault skill to a task |
| `prompts/rag-design.md` | Codex CLI custom prompt: the 12-step design-before-code flow |

## Regenerate the index

```bash
python3 adapters/codex/build_codex_index.py           # writes SKILLS.md and skills_index.json
python3 adapters/codex/build_codex_index.py --check   # CI: exit 1 if out of date
python3 adapters/codex/build_codex_index.py --stdout  # print JSON only
```

Standard library only. A tool named in a SKILL.md but not yet on disk is listed
with `"exists": false` (shown as "pending" in `SKILLS.md`). Run it after any
change to a SKILL.md, a tool or a prompt.

## Index entry

```json
{
  "name": "rag-retrieval-optimization",
  "description": "Improves and debugs RAG retrieval - dense, sparse BM25 and hybrid search ...",
  "skill_md": "skills/rag-retrieval-optimization/SKILL.md",
  "run_from": "skills/rag-retrieval-optimization",
  "tools": [{"name": "hybrid_search.py", "path": "skills/rag-retrieval-optimization/scripts/hybrid_search.py", "exists": true}],
  "prompts": ["retrieval.implement-hybrid-search", "retrieval.optimize-retrieval"],
  "references": ["skills/rag-retrieval-optimization/references/techniques.md"]
}
```

## Codex CLI custom prompts

Copy the files in `prompts/` to your Codex prompts folder (by default
`~/.codex/prompts/`) and invoke them from the Codex prompt menu. Argument
placeholder syntax can differ between Codex versions; check your version's
documentation and adjust `$ARGUMENTS` if needed.

```bash
mkdir -p ~/.codex/prompts && cp adapters/codex/prompts/*.md ~/.codex/prompts/
```

How to use the whole repository with Codex and ChatGPT: `docs/CODEX.md`.
