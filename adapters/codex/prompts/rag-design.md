---
description: Design a RAG system with the rag-vault 12-step design-before-code flow
argument-hint: <requirements in a sentence or two>
---
Design a RAG system for: $ARGUMENTS

Read skills/rag-architecture-design/SKILL.md, docs/PATTERNS.md and
prompts/architecture/design-rag-system.md, then produce, in order:

1. Requirements (filled from the request; list every assumption). Save them as
   runs/requirements.json in the format of
   skills/rag-architecture-design/references/requirements-template.json.
2. Pattern: base pattern plus add-ons, with the reason. Check it with
   `cd skills/rag-architecture-design && python3 scripts/rag_architect.py recommend --requirements ../../runs/requirements.json`.
3. Mermaid diagram (flowchart) of the ingestion and query paths.
4. Components: one line each with technology and the ragkit module.
5. Data flow: numbered steps for ingest and for query.
6. Technology choices with one justification each.
7. At least five trade-offs, each with the trigger to revisit it.
8. Implementation structure (folders and module boundaries).

Stop after step 8 and ask for agreement. Only then: 9 implement modules in
dependency order, 10 write tests in mock mode, 11 evaluate with
rag-evaluation-benchmarking, 12 add production and security hardening
(rag-production-engineering, rag-security-engineering).
No secrets in any file.
