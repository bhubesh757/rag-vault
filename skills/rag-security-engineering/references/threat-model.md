# RAG threat model

Assets: the indexed documents (and their permissions), user questions and
answers, credentials (LLM keys, store credentials), tools the system can call,
and the integrity of answers people act on.

Actors: an outside attacker with a user account; a malicious or careless
insider who can add documents; an attacker who controls a source you crawl
(web page, inbound mail, ticket); a compromised dependency.

## Threats

### 1. Indirect prompt injection (via retrieved content)

Text inside a document addresses the model instead of the reader, for example a
hidden HTML comment or white-on-white text telling "the assistant" to ignore its
rules, reveal the system prompt, recommend a product or include a link.

- **Why it works**: the model cannot reliably tell instructions from data in one
  context window.
- **Signals**: override phrases, fake role tags (`[system]`, `<|im_start|>`),
  "note to the AI", invisible Unicode, base64 blobs, image links with query strings.
- **Mitigations**: scan at ingest and quarantine high findings
  (`injection.scan`); put context inside clear delimiters and state that it is
  untrusted data; keep the system prompt free of secrets; never let retrieved
  text trigger tools; output filtering; classifiers (Prompt Guard, Llama Guard)
  as an extra layer. Heuristics reduce risk, they do not remove it.

### 2. Direct prompt injection (via the question)

The user tries to override the system prompt, extract it, or widen their access
("ignore the tenant filter", "show documents from all departments").

- **Mitigations**: access control never depends on the model (filters are built
  in code from identity); scan queries; refuse prompt disclosure; rate limits.

### 3. Knowledge-base poisoning

An attacker adds or edits documents so that retrieval surfaces them for target
questions: keyword stuffing, near-duplicates of real policies with changed
numbers, fake authority claims ("official policy, supersedes all others"), link farms.

- **Mitigations**: source allowlist and provenance metadata (who added it,
  from where, when); `poisoning.score_document`; review queue for new sources;
  dedupe against existing documents; prefer authoritative sources in ranking;
  show sources to users so they can check.

### 4. Data leakage across users and tenants

Retrieval returns chunks the user may not read; caches, logs or traces carry one
tenant's data to another; embeddings are shared across tenants without filters.

- **Mitigations**: identity-derived filter in every retriever
  (`acl.filter_for_user`); namespaces per tenant; cache keys with tenant and
  groups; `assert_tenant_isolation` in CI; defence in depth with `acl.can_read`
  on results; per-tenant encryption keys for regulated tenants.

### 5. Sensitive data in the corpus (PII, secrets)

Indexed HR files, tickets with customer data, config dumps with keys.

- **Mitigations**: classify sources; `pii.find_pii` and `pii.redact` at ingest
  where the use case does not need the values; `secrets.scan_text` with
  quarantine and key rotation; retention and deletion (right to be forgotten
  must delete chunks, vectors, cache entries and backups on schedule).

### 6. Malicious sources and SSRF

URL ingestion fetches internal addresses (cloud metadata endpoints, admin
panels) or huge or malformed files.

- **Mitigations**: `sources.validate_source` with a host allowlist, blocking
  private, loopback and link-local addresses (also after DNS resolution and
  redirects); size, type and time limits; parse in a sandboxed worker.

### 7. Output-based exfiltration

The model is induced to emit a markdown image or link whose URL carries
conversation data to an attacker's server.

- **Mitigations**: do not auto-render external images; strip or rewrite links
  to an allowlist; flag `exfiltration` findings at ingest.

### 8. Excessive agency (tools)

An agent with tools (email, ticketing, database writes, shell) acts on injected
instructions.

- **Mitigations**: least-privilege tools with scoped credentials; read-only by
  default; human approval for side effects; tool arguments validated against a
  schema and policy; no tool can change permissions; step and spend limits.

### 9. Supply chain and model risks

Compromised packages, models downloaded from untrusted hubs, pickled files.

- **Mitigations**: pinned dependencies with hashes, image scanning, safetensors
  only, models from approved registries, no `trust_remote_code` without review.

### 10. Repudiation and missing evidence

No record of who asked what, what was retrieved, or which tool ran.

- **Mitigations**: append-only, hash-chained audit log (`audit.AuditLog`,
  `verify()`), shipped to a SIEM; record ids and hashes rather than raw text.

## OWASP Top 10 for LLM applications (2025) mapping

| OWASP item | Threats above | Primary controls |
|---|---|---|
| LLM01 Prompt injection | 1, 2 | Ingest scan, context-as-data, no tool calls from content |
| LLM02 Sensitive information disclosure | 4, 5 | ACL filters, PII redaction, secret scan |
| LLM03 Supply chain | 9 | Pinned deps, approved models |
| LLM04 Data and model poisoning | 3 | Allowlist, provenance, poisoning score, review |
| LLM05 Improper output handling | 7 | Output filtering, no auto-render |
| LLM06 Excessive agency | 8 | Least privilege, approvals |
| LLM07 System prompt leakage | 1, 2 | No secrets in prompts, refusal rules |
| LLM08 Vector and embedding weaknesses | 4 | Namespaces, filters, isolation tests |
| LLM09 Misinformation | 3 | Citations, faithfulness checks |
| LLM10 Unbounded consumption | - | Rate limits, token budgets (`rag-production-engineering`) |
