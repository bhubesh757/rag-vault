# Using rag-vault with ChatGPT and Codex

rag-vault's skills are written for Claude Code (Claude Skills: a folder with a
`SKILL.md` whose frontmatter tells Claude when to load it). **Claude Skills and
ChatGPT/Codex do not share a format**, and neither ChatGPT nor Codex loads a
skill folder on its own. Nothing here converts the skills. Instead, the
adapter wraps the parts that are plain files and plain Python, which any agent
can use:

```mermaid
flowchart LR
    subgraph Shared["Shared by every agent"]
        SK["skills/*/SKILL.md (instructions)"]
        TL["skills/*/scripts/*.py (tools)"]
        PR["prompts/*/*.md (prompt library)"]
        RK["shared/ragkit (library)"]
    end
    CL[Claude Code] -->|"loads skills by description"| SK
    AG[AGENTS.md] --> CX[Codex]
    IDX["adapters/codex/SKILLS.md and skills_index.json"] --> CX
    IDX --> GPT[ChatGPT project or GPT]
    CX -->|reads| SK
    CX -->|runs| TL
    CX -->|renders| PR
    GPT -->|reads uploaded| SK
    GPT -->|follows| PR
    TL --> RK
```

| | Claude Code | Codex (CLI, IDE, cloud) | ChatGPT |
|---|---|---|---|
| Finds the right skill | Automatically, from the SKILL.md description | From `AGENTS.md` + `adapters/codex/SKILLS.md` | From the project instructions + uploaded `SKILLS.md` |
| Reads instructions | Loads SKILL.md | Reads SKILL.md as a file | Reads uploaded SKILL.md |
| Runs tools | Yes | Yes, in the repository | You run the commands it writes (or code execution on an uploaded copy) |
| Uses prompts | `prompt_render.py` | `prompt_render.py` | Paste a rendered prompt |

## Codex

1. **Clone the repository** and open it in Codex. Codex reads `AGENTS.md` at the
   repository root: layout, how to run tools, mock mode, tests, conventions and
   the no-secrets rule.
2. **Check the setup** (no keys needed):

   ```bash
   pip install -r requirements.txt
   python3 tests/selftest.py
   ```

3. **Ask for work by skill or by task.** Codex picks the skill from
   `adapters/codex/SKILLS.md`, reads its `SKILL.md` and runs its tools:

   - "Use rag-chunking-engineering to compare fixed, recursive and markdown
     chunking on shared/sample_corpus with the eval questions."
   - "Use rag-security-engineering to scan docs/ before we index it."
   - "Design a RAG system for 200k PDFs on Azure with per-department access."
     (Codex follows the 12-step design-before-code flow from
     `rag-architecture-design` and stops after the implementation structure.)

4. **Optional custom prompts** for the Codex CLI:

   ```bash
   mkdir -p ~/.codex/prompts && cp adapters/codex/prompts/*.md ~/.codex/prompts/
   ```

   `rag-skill` applies one skill to a task; `rag-design` runs the 12-step design
   flow. Argument syntax (`$ARGUMENTS`) can differ by Codex version; adjust if needed.

5. **Keep the index current** after editing a SKILL.md, a tool or a prompt:

   ```bash
   python3 adapters/codex/build_codex_index.py
   python3 adapters/codex/build_codex_index.py --check   # in CI
   ```

## ChatGPT

1. Create a project (or a custom GPT) and paste the instructions from
   `adapters/codex/chatgpt-instructions.md`.
2. Upload as files: `adapters/codex/SKILLS.md`, `docs/PATTERNS.md`, the
   `SKILL.md` and `references/` files of the skills you use most, and the
   matching `prompts/*.md`.
3. Ask as you would ask an engineer. ChatGPT reads the skill, answers in its
   format and gives you the exact commands to run locally; paste the output back
   for interpretation.
4. For a structured deliverable, render a prompt locally and paste it:

   ```bash
   python3 skills/rag-prompt-engineering/scripts/prompt_render.py render debugging.debug-rag-pipeline \
     --vars my-vars.json --out runs/prompt.md
   ```

## Running tools from any agent

- Run each tool from its skill folder: `cd skills/<skill> && python3 scripts/<tool>.py --help`.
- Use `--mock` for offline, deterministic runs (no key, no network).
- Exit codes: 0 ok, 1 check failed, 2 bad input, 3 optional package missing
  (install the package the message names, or skip).
- Keys only from environment variables; never paste keys into a chat or a file.

## Installing the Claude skills (for comparison)

Claude Code users install the skills themselves instead of using this adapter:

```bash
python3 install_skills.py install all            # ~/.claude/skills
python3 install_skills.py install all --project  # ./.claude/skills
```

The installer copies `ragkit` into each installed skill, so its tools run
outside the repository. Codex and ChatGPT work from the repository clone instead.
