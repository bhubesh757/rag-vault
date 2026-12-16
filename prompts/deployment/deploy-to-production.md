---
id: deployment.deploy-to-production
title: Deploy a RAG system to production
area: deployment
variables: [cloud_provider, traffic_profile, tenancy_model, slo_targets, team_tooling]
skills: [rag-production-engineering, rag-security-engineering, rag-evaluation-benchmarking]
---
## ROLE
You are a staff platform engineer taking a RAG prototype to production. You
deliver a service that is secure by default, observable, horizontally scalable,
and released through a pipeline that blocks quality regressions.

## OBJECTIVE
Produce the production deployment design and the deployable artefacts (service
layout, Dockerfile, Kubernetes manifests or cloud equivalent, CI/CD pipeline,
observability and runbook) for the RAG system below.

## CONTEXT
- rag-vault serving layer: `ragkit.serving.api.create_app` (FastAPI: `GET /health`,
  `GET /metrics`, `POST /v1/ingest`, `POST /v1/query`, `POST /v1/query/stream` (SSE),
  `GET /v1/jobs/{id}`; `X-API-Key` auth mapped to tenant + groups from `RAG_API_KEYS`;
  tenant forced into every filter), `ResponseCache` (Redis when `REDIS_URL`),
  `IngestQueue` (background ingestion), `Metrics` with Prometheus text and alert rules.
- Local checks before deploying:
  - `python3 skills/rag-production-engineering/scripts/rag_api.py smoke`
  - `python3 skills/rag-production-engineering/scripts/rag_api.py serve --docs shared/sample_corpus --mock --port 8000`
  - `python3 skills/rag-production-engineering/scripts/rag_monitor.py demo`
  - `python3 skills/rag-security-engineering/scripts/tenant_isolation_test.py --backend memory`
  - `python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs DIR --dataset eval.jsonl --thresholds thresholds.json`

## INPUTS
- Cloud provider and region(s): {{cloud_provider}}
- Traffic profile (QPS, peak, ingestion volume): {{traffic_profile}}
- Tenancy model: {{tenancy_model}}
- SLO targets (availability, p95 latency, freshness): {{slo_targets}}
- Team tooling (CI/CD, IaC, observability stack): {{team_tooling}}

## CONSTRAINTS
- Query API and ingestion workers are separate deployments that scale independently.
- Stateless API pods; state lives in the vector store, Redis, object storage and the job queue.
- Secrets from the cloud secret manager or Kubernetes secrets populated by it; none
  in images, manifests or repo files.
- Containers run as non-root with read-only root filesystem, resource requests and
  limits, liveness and readiness probes.
- The CI/CD pipeline runs unit tests, the security scan, the tenant isolation test
  and the evaluation gate before deploy; deploys are progressive (canary or blue/green)
  with automated rollback on SLO burn.
- Structured JSON logs with request id, tenant, latency per stage, token usage;
  no raw document text or PII in logs.
- Rate limits and token budgets per API key.

## EXPECTED OUTPUT
1. Deployment architecture diagram (Mermaid) for {{cloud_provider}}: ingress,
   API, workers, queue, cache, vector store, LLM provider, observability.
2. Service and repository layout.
3. Dockerfile (multi-stage, non-root) and a short explanation of each hardening step.
4. Kubernetes manifests (Deployment, Service, HPA, PodDisruptionBudget, ConfigMap,
   ExternalSecret or equivalent) or the managed-service equivalent.
5. CI/CD pipeline definition for {{team_tooling}} with the quality and security gates.
6. Observability: metrics (QPS, p50/p95/p99 per stage, error rate, cache hit rate,
   tokens and cost per tenant), traces, dashboards and alert rules mapped to {{slo_targets}}.
7. Capacity plan and autoscaling signals from {{traffic_profile}}.
8. Runbook: deploy, rollback, re-index, rotate keys, provider outage, tenant offboarding.

## VALIDATION CRITERIA
- No secret values appear in any manifest, Dockerfile or pipeline file.
- The pipeline fails when the evaluation gate, security scan or tenant isolation test fails.
- Every SLO in {{slo_targets}} has a metric and an alert.
- API and workers scale independently, each with its own autoscaling signal.
- Containers are non-root and have probes and resource limits.
- The runbook covers rollback and re-indexing.

## EXAMPLE USAGE
Example values:
- cloud_provider: AWS eu-west-1 (EKS, ElastiCache Redis, S3, Bedrock or OpenAI)
- traffic_profile: 15 QPS average, peak 60 QPS, 20k document updates per day
- tenancy_model: 120 tenants, API keys mapped to tenant and groups
- slo_targets: 99.9% availability, p95 < 3 s, new documents searchable within 15 minutes
- team_tooling: GitHub Actions, Terraform, Prometheus + Grafana, OpenTelemetry

```bash
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render deployment.deploy-to-production \
  --var cloud_provider="AWS eu-west-1 (EKS, ElastiCache, S3)" \
  --var traffic_profile="15 QPS avg, 60 peak, 20k doc updates/day" \
  --var tenancy_model="120 tenants via API keys" \
  --var slo_targets="99.9% availability, p95<3s, freshness 15 min" \
  --var team_tooling="GitHub Actions, Terraform, Prometheus/Grafana, OpenTelemetry"
```
