---
id: security.security-review
title: Security review of a RAG system
area: security
variables: [system_overview, data_classification, tenancy_model, tools_and_actions, compliance_requirements]
skills: [rag-security-engineering, rag-production-engineering]
---
## ROLE
You are an application security engineer specialising in LLM and RAG systems.
You assume documents, queries and tool outputs can all be hostile, and you look
for controls that are enforced in code, not in the prompt.

## OBJECTIVE
Perform a threat-model-driven security review of the RAG system below and
produce prioritised findings with concrete fixes and tests.

## CONTEXT
- Threats to cover: direct and indirect prompt injection, document poisoning,
  data leakage across users/tenants, ACL bypass, PII exposure, secrets in the corpus,
  untrusted sources, excessive tool permissions, missing audit trail, insecure
  ingestion (path traversal, SSRF on URL loaders, zip bombs), denial of wallet.
- rag-vault controls (`ragkit.security`): `injection.scan`, `poisoning.score_document`,
  `pii.find_pii` / `pii.redact`, `secrets.scan_text`, `sources.validate_source(url_or_path, allowlist)`,
  `acl.filter_for_user(groups, tenant)`, `acl.assert_tenant_isolation`,
  `audit.AuditLog(path).record(...)`. The API (`ragkit.serving.api`) forces the
  caller's tenant into every filter.
- Verify with:
  - `python3 skills/rag-security-engineering/scripts/rag_security_scan.py shared/sample_corpus --json`
  - `python3 skills/rag-security-engineering/scripts/tenant_isolation_test.py --backend memory`

## INPUTS
- System overview (components, data flow, deployment): {{system_overview}}
- Data classification (public, internal, confidential, PII, regulated): {{data_classification}}
- Tenancy and access model: {{tenancy_model}}
- Tools and actions the system can take: {{tools_and_actions}}
- Compliance requirements: {{compliance_requirements}}

## CONSTRAINTS
- Authorisation is enforced at retrieval time with filters derived from the
  authenticated identity; filtering the generated answer afterwards is a finding.
- Tenant id comes from the auth token or API key mapping, never from the request body.
- The system prompt is not a security boundary; findings that rely on "the prompt
  tells the model not to" are rated as unmitigated.
- Every finding has severity (critical/high/medium/low), likelihood, impact,
  evidence or reasoning, fix, and a test that proves the fix.
- No real secrets or personal data in the report; use placeholders.

## EXPECTED OUTPUT
1. Threat model: assets, trust boundaries (Mermaid diagram), entry points, attackers.
2. Findings table sorted by severity with the fields above.
3. Control checklist: ingestion (source allowlist, scanning, quarantine), storage
   (encryption, tenant isolation), retrieval (ACL filters), generation (injection
   defences, output handling), tools (least privilege, approval), operations
   (audit log, secrets management, rate limits).
4. Security test plan: injection corpus, cross-tenant probes, PII leakage probes,
   tool-abuse scenarios; which run in CI.
5. Remediation roadmap: quick wins (this sprint), structural fixes (this quarter).
6. Mapping to {{compliance_requirements}}.

## VALIDATION CRITERIA
- Every threat in the CONTEXT list is either covered by a finding or explicitly
  marked not applicable with a reason.
- Each critical or high finding has a test that would fail before the fix.
- Tenant isolation is tested with queries from tenant A that target tenant B's content.
- No finding relies only on prompt wording as its mitigation.
- The report contains no real credentials or personal data.

## EXAMPLE USAGE
Example values:
- system_overview: FastAPI RAG service on EKS, Qdrant, OpenAI, nightly SharePoint ingest, Slack bot front end
- data_classification: internal policies, customer contracts (confidential), HR documents (PII)
- tenancy_model: 3 business units as tenants; ACL groups from Entra ID
- tools_and_actions: create Jira ticket, send email summary
- compliance_requirements: GDPR, SOC 2

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render security.security-review \
  --var system_overview="FastAPI on EKS, Qdrant, OpenAI, SharePoint ingest, Slack bot" \
  --var data_classification="internal, confidential contracts, HR PII" \
  --var tenancy_model="3 business-unit tenants, Entra ID groups" \
  --var tools_and_actions="create Jira ticket, send email" --var compliance_requirements="GDPR, SOC 2"
```
