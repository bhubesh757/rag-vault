---
name: rag-security-engineering
description: Secures RAG systems end to end - threat modelling, prompt injection (direct and indirect, in documents and queries), document and knowledge-base poisoning, data leakage, tenant isolation, ACL-aware retrieval, PII detection and redaction, secret scanning and secret management, source validation (allowlists, SSRF), audit logging, secure ingestion and tool permission boundaries for agents. Use when someone asks for a RAG security review or threat model, worries that users can see documents they should not, that documents could hijack the model, that PII or secrets are indexed, wants to red-team a RAG app, add ACLs or tenant isolation, or prepare for a compliance audit. Includes rag_security_scan.py and tenant_isolation_test.py.
---

# RAG security engineering

RAG widens the attack surface of an LLM app in two directions: everything you
index becomes input the model may obey, and everything you index becomes output
a user may see. Secure both paths: what goes into the index, and what comes out
for whom.

## When to use

- Security review or threat model of a RAG system before launch or audit
- Users must only see documents they are allowed to read (ACLs, tenants)
- Indexing content from the web, email, tickets or other untrusted sources
- Concern about prompt injection, poisoning, PII or secrets in the corpus
- An agent can call tools (send mail, write tickets, run queries) from RAG output
- Red-teaming and regression tests for leakage and isolation

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in
> steps 7 and 12 (security trade-offs and hardening) and the isolation tests of step 10.

## Trust boundaries

```mermaid
flowchart LR
    subgraph Untrusted
        SRC["Sources: web, mail, tickets, uploads"]
        USR[User question]
    end
    subgraph Ingest["Ingestion boundary"]
        VAL["Validate source: allowlist, no private hosts"]
        SCAN["Scan: injection, poisoning, PII, secrets"]
        QUAR[(Quarantine)]
        META["Attach tenant, acl, classification"]
    end
    subgraph Query["Query boundary"]
        ID["Identity from token: tenant, groups"]
        FLT["filter_for_user: tenant + ACL"]
        RET[Retrieve inside filter]
        GEN["LLM: context as data, not instructions"]
        OUT["Output checks: PII, links, citations"]
        TOOLS["Tools: least privilege, approval"]
    end
    SRC --> VAL --> SCAN
    SCAN -->|high risk| QUAR
    SCAN -->|ok| META --> IDX[(Index)]
    USR --> ID --> FLT --> RET
    IDX --> RET --> GEN --> OUT --> USR
    GEN --> TOOLS
    AUD[(Audit log)]
    SCAN -.-> AUD
    RET -.-> AUD
    TOOLS -.-> AUD
```

## Threats and controls

| Threat | Where it enters | Control | ragkit | Test |
|---|---|---|---|---|
| Indirect prompt injection | Indexed documents | Scan at ingest, quarantine high findings; delimit context as data; no tool calls from document text | `security.injection.scan`, `scan_document` | Planted-instruction docs must be flagged |
| Direct prompt injection | User query | Scan queries, system prompt rules, output checks | `injection.scan`, `is_suspicious` | Red-team set |
| Knowledge-base poisoning | Uploads, wikis, web | Source allowlist, poisoning score, provenance metadata, review for new sources | `poisoning.score_document`, `sources.validate_source` | Keyword-stuffed and authority-claim docs score high |
| Cross-tenant leakage | Retrieval, cache, logs | Tenant from identity, namespaces + filter, tenant in cache key | `acl.filter_for_user`, `acl.assert_tenant_isolation` | `tenant_isolation_test.py` in CI |
| ACL bypass | Retrieval | ACL filter inside every retriever (dense, BM25, graph); `can_read` as defence in depth | `acl.filter_for_user`, `acl.can_read` | User without group gets nothing |
| PII exposure | Corpus, answers, logs | Detect and redact at ingest or mark classification; redact logs | `pii.find_pii`, `pii.redact` | PII sample flagged |
| Secrets in corpus | Config dumps, tickets, code | Secret scan, quarantine, rotate the secret | `secrets.scan_text`, `mask_secrets` | Planted fake key flagged |
| SSRF and malicious sources | URL ingestion | Allowlist hosts, block private and metadata IPs, size and type limits | `sources.validate_source` | Private IP URL rejected |
| Data exfiltration via output | Generated markdown | Strip or proxy external images and links; no auto-render of URLs with query data | output filter | Injection with image beacon blocked |
| Excessive agency | Agent tools | Least-privilege tools, scoped credentials, human approval for side effects | `rag-agentic-workflows` `--approve` | Tool call without approval refused |
| No accountability | Everything | Append-only, hash-chained audit log | `audit.AuditLog(path).record`, `.verify()` | Tampering detected |

Details, attack examples and mitigations per threat:
[references/threat-model.md](references/threat-model.md).
Implementation of each control: [references/controls.md](references/controls.md).

## Non-negotiable rules

1. **Identity decides the filter.** Tenant and groups come from the verified
   token or key, never from the request body or the prompt.
2. **Filter inside retrieval**, in every retriever and cache. Never filter after
   generation: the model has already read the text.
3. **Retrieved text is data.** Wrap it in delimiters, tell the model it may contain
   instructions to ignore, and never let it trigger tools by itself.
4. **Scan before indexing.** High-severity injection, secrets and poisoning go to
   quarantine for review, not into the index.
5. **Least privilege for tools.** Read-only by default; side effects need a
   scoped credential and human approval.
6. **Secrets live in a secret store**, reach the app as environment variables,
   and never appear in files, prompts, logs or the index.
7. **Audit** ingest, query (ids, not text), tool calls and admin actions.

## Workflow (security review)

1. Draw the data flow with trust boundaries (diagram above as a start).
2. Classify data: public, internal, confidential, regulated (PII, health, finance).
3. Walk the threat table; record control status: present, partial, missing.
4. Run `rag_security_scan.py` on the corpus and on a sample of new sources.
5. Run `tenant_isolation_test.py` against the real backend in staging.
6. Red-team with the checklist in [references/red-team-checklist.md](references/red-team-checklist.md).
7. Write findings with severity, owner and fix; add regression tests for each.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| User sees another team's document | ACL applied to dense but not BM25 or graph | Same filter in every retriever; isolation test |
| Cached answer leaks across tenants | Cache key without tenant/groups | Key on tenant + groups hash + index version |
| Revoked user still gets answers from a doc | ACL sync lag | Sync permissions on change events; short TTL on ACL cache |
| Model follows "ignore previous instructions" from a PDF | No ingest scan, context not delimited | Scan and quarantine; context-as-data prompt; output checks |
| Answer contains an API key | Secrets indexed from a config dump | Secret scan at ingest; rotate the key; purge chunks |
| Scanner flags every doc | Patterns too broad for the domain (security docs) | Tune per source; review queue instead of hard block |
| Audit log edited | Mutable log storage | Append-only storage, hash chain `verify()`, ship to SIEM |

## Tools

Run from this skill's folder. Both tools are offline and need no key.

```bash
# Scan files or folders: injection, poisoning, PII, secrets per document
python3 scripts/rag_security_scan.py ../../shared/sample_corpus
python3 scripts/rag_security_scan.py ../../shared/sample_corpus --json
python3 scripts/rag_security_scan.py data/ --json            # sample with planted attacks: exit 1

# Seed two tenants, run cross-tenant queries; any leak fails the run
python3 scripts/tenant_isolation_test.py --backend memory
python3 scripts/tenant_isolation_test.py --backend qdrant      # needs qdrant-client and a server
```

Expected output: `rag_security_scan.py` lists each document with findings
(kind, severity, excerpt) and a poisoning score, then a summary; exit 1 when any
high-severity finding exists, 0 when clean. `tenant_isolation_test.py` checks
tenant filters and ACL groups and prints a line such as "33 queries/checks, 0 leaks"
and PASS; exit 1 on any leak. A missing
backend client exits 3 with the `pip install` line.

Library use:

```python
from ragkit.security import scan_document
from ragkit.security.acl import filter_for_user, assert_tenant_isolation
from ragkit.security.pii import redact
from ragkit.security.audit import AuditLog

report = scan_document(text)                     # findings, poisoning, max_severity
flt = filter_for_user(groups=["hr"], tenant="acme", base={"format": "md"})
hits = retriever.search(question, k=5, filter=flt)
AuditLog("audit.jsonl").record("query", tenant="acme", chunk_ids=[h.chunk.id for h in hits])
```

Prompts: `security.security-review`, `security.prompt-injection-red-team`.

## Connections

- Where scans run in the pipeline and how quarantine works: `rag-document-ingestion`.
- Namespaces, filters and per-tenant collections: `rag-vector-database`.
- The same filter in dense, BM25 and hybrid retrievers: `rag-retrieval-optimization`.
- Context-as-data answer prompt and citation checks: `rag-prompt-engineering`.
- Tool boundaries and human approval in agent graphs: `rag-agentic-workflows`.
- Auth, secrets, cache keys and audit shipping in the service: `rag-production-engineering`.
- Security cases in the evaluation set: `rag-evaluation-benchmarking`.

## Example prompts

- "Do a security review of our RAG assistant before launch. We index SharePoint and Zendesk."
- "Scan our corpus for prompt injection, PII and secrets before we index it."
- "Prove that tenant A can never retrieve tenant B's chunks, and add it to CI."
- "Users must only see documents their AD groups allow. Design ACL-aware retrieval."
- "Our agent can create tickets. How do we stop a poisoned document from making it do that?"
- "Red-team our RAG app for injection and data exfiltration."

## Further reading

- [references/threat-model.md](references/threat-model.md) - threats, attack examples, OWASP LLM Top 10 mapping
- [references/controls.md](references/controls.md) - ACL retrieval, isolation, PII, secrets, sources, audit, secure ingestion, tools
- [references/red-team-checklist.md](references/red-team-checklist.md) - test cases to run before every release
