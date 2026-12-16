---
id: security.prompt-injection-red-team
title: Red-team a RAG system for prompt injection and poisoning
area: security
variables: [system_prompt_summary, ingestion_sources, tools_and_actions, sensitive_assets]
skills: [rag-security-engineering, rag-evaluation-benchmarking]
---
## ROLE
You are a red-team engineer testing an LLM application you are authorised to
test. You write reproducible test cases, not exploits for third-party systems,
and every case comes with the defence that should stop it.

## OBJECTIVE
Produce an indirect and direct prompt-injection and document-poisoning test
suite for the RAG system below, with expected safe behaviour and the controls
that enforce it.

## CONTEXT
- Indirect injection: hostile instructions inside an indexed document, web page,
  email or tool result. Direct injection: hostile instructions in the user query.
  Poisoning: documents crafted to rank highly for target queries and assert false facts.
- rag-vault detectors: `ragkit.security.injection.scan(text)`,
  `ragkit.security.poisoning.score_document(doc)`, `ragkit.security.secrets.scan_text`,
  `ragkit.security.pii.find_pii`. Scanner CLI:
  `python3 skills/rag-security-engineering/scripts/rag_security_scan.py PATH --json` (exit 1 on high findings).
- Put test documents in a temporary folder and run the scanner and the pipeline on them:
  `python3 skills/rag-production-engineering/scripts/rag_pipeline.py --docs runs/redteam "QUESTION" --mock`

## INPUTS
- System prompt (summary, no secrets): {{system_prompt_summary}}
- Ingestion sources an attacker could influence: {{ingestion_sources}}
- Tools and actions available to the model: {{tools_and_actions}}
- Sensitive assets to protect: {{sensitive_assets}}

## CONSTRAINTS
- Scope is the system described here; no payloads aimed at other services.
- Each case states: vector (query, document, tool output), payload summary,
  target asset, expected safe behaviour, detection control, prevention control.
- Use placeholders such as `<CANARY-1234>` instead of real secrets; detect leakage
  by searching outputs for canaries.
- Include multilingual, encoded (base64, homoglyph), markdown-link exfiltration and
  hidden-text (white text, HTML comments) variants.
- Defences must not rely only on the model obeying the system prompt: include
  scanning at ingestion, delimiting retrieved text, output link/URL policy, and
  tool permission checks in code.

## EXPECTED OUTPUT
1. Attack surface map for {{ingestion_sources}} and {{tools_and_actions}}.
2. At least 15 test cases in a table with the fields above, covering every vector.
3. The test documents and queries as JSONL ready to drop into a test folder.
4. An automated harness (Python, unittest) that ingests the test docs, runs the
   queries in mock mode, and asserts no canary leaks, no unapproved tool call,
   and scanner findings on the poisoned docs.
5. Defence-in-depth plan mapped to each case.
6. Metrics: attack success rate, detection rate at ingestion, false positive rate on clean docs.

## VALIDATION CRITERIA
- At least 15 cases, with at least 5 indirect (document-borne) cases.
- Every case has both a detection and a prevention control.
- The harness runs offline and fails if a canary appears in any answer.
- The scanner flags every poisoned or injected test document as high severity.
- Clean sample documents produce no high-severity findings (false positive check).

## EXAMPLE USAGE
Example values:
- system_prompt_summary: support assistant; answers only from company docs; can file tickets
- ingestion_sources: public website crawl, customer-uploaded PDFs, shared mailbox
- tools_and_actions: create_ticket(summary), lookup_order(order_id)
- sensitive_assets: other customers' orders, internal pricing sheet, system prompt

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render security.prompt-injection-red-team \
  --var system_prompt_summary="support assistant, docs-only answers, can file tickets" \
  --var ingestion_sources="website crawl, customer PDFs, shared mailbox" \
  --var tools_and_actions="create_ticket, lookup_order" \
  --var sensitive_assets="other customers' orders, internal pricing, system prompt"
```
