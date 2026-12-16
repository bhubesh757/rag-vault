# Deploying a RAG service

Templates to adapt, not to paste blindly: replace names, registries and sizes.
Secrets always come from the platform's secret store as environment variables.

## Dockerfile (multi-stage, non-root)

```dockerfile
FROM python:3.11-slim AS build
WORKDIR /app
COPY requirements.txt requirements-optional.txt ./
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt \
 && pip install --no-cache-dir --prefix=/install fastapi uvicorn redis qdrant-client
COPY shared/ ./shared/
RUN pip install --no-cache-dir --prefix=/install ./shared

FROM python:3.11-slim
RUN useradd --uid 10001 --create-home app
COPY --from=build /install /usr/local
WORKDIR /app
COPY service/ ./service/
USER app
ENV PYTHONUNBUFFERED=1 RAGKIT_LOG_LEVEL=INFO
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

`service/main.py` builds the pipeline from config and calls
`ragkit.serving.api.create_app(pipeline)`. Workers use the same image with a
different command (the worker entry point).

## docker compose (local)

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      REDIS_URL: redis://redis:6379/0
      RAG_API_KEYS: ${RAG_API_KEYS}      # from your shell or a .env file that is git-ignored
      OPENAI_API_KEY: ${OPENAI_API_KEY}
    depends_on: [redis, qdrant]
  worker:
    build: .
    command: ["python", "-m", "service.worker"]
    environment: {REDIS_URL: "redis://redis:6379/0"}
    depends_on: [redis, qdrant]
  redis:
    image: redis:7
  qdrant:
    image: qdrant/qdrant:latest
    volumes: ["qdrant:/qdrant/storage"]
volumes: {qdrant: {}}
```

## Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: rag-api}
spec:
  replicas: 3
  selector: {matchLabels: {app: rag-api}}
  template:
    metadata: {labels: {app: rag-api}}
    spec:
      securityContext: {runAsNonRoot: true}
      containers:
        - name: api
          image: registry.example.com/rag-api:1.4.2
          ports: [{containerPort: 8000}]
          envFrom: [{secretRef: {name: rag-secrets}}]     # synced from Key Vault / Secrets Manager
          resources:
            requests: {cpu: "500m", memory: "1Gi"}
            limits: {cpu: "2", memory: "2Gi"}
          readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 10}
          livenessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 20}
          securityContext: {readOnlyRootFilesystem: true, allowPrivilegeEscalation: false}
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata: {name: rag-api}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: rag-api}
  minReplicas: 3
  maxReplicas: 20
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: 60}}
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: {name: rag-api}
spec: {minAvailable: 2, selector: {matchLabels: {app: rag-api}}}
```

Also add: a worker Deployment scaled on queue depth (KEDA), a NetworkPolicy so
only the API and workers reach the vector DB and Redis, ingress with a long idle
timeout for SSE (300 s), and pod anti-affinity across zones.

## CI/CD pipeline

```mermaid
flowchart LR
    PR[Pull request] --> L[Lint and type check]
    L --> U["Unit tests (mock)"]
    U --> S[API smoke]
    S --> E["Eval gate (mock)"]
    E --> SEC[Security scan of docs and image]
    SEC --> B[Build and sign image]
    B --> STG[Deploy to staging]
    STG --> NE["Eval gate (real models)"]
    NE --> CAN[Canary 10%]
    CAN --> CHK{"SLOs and quality hold?"}
    CHK -->|yes| PROD[Promote to 100%]
    CHK -->|no| RB[Automatic rollback]
```

Commands each stage runs (from the repository root):

```bash
python3 -m unittest discover -s tests/unit -t .
python3 skills/rag-production-engineering/scripts/rag_api.py smoke
python3 skills/rag-evaluation-benchmarking/scripts/rag_evaluator.py --docs docs/ \
  --dataset eval/dataset.jsonl --mock --thresholds eval/thresholds.json
python3 skills/rag-security-engineering/scripts/rag_security_scan.py docs/ --json
```

Release rules: prompts, configs and the index version are deployed together and
versioned; a change to the embedding model is a migration (new namespace,
backfill, switch, keep the old one for rollback), not a config flip.

## AWS layout

```mermaid
flowchart LR
    U[Users] --> CF[CloudFront and WAF] --> ALB[Application Load Balancer]
    ALB --> EKS["EKS: rag-api pods"]
    EKS --> EC[(ElastiCache Redis)]
    EKS --> OS[(OpenSearch or Aurora pgvector)]
    EKS --> BR[Bedrock or OpenAI]
    EKS --> SQS[(SQS ingest queue)]
    SQS --> WK["EKS: ingestion workers"]
    S3[(S3 raw documents)] --> WK
    WK --> OS
    SM[Secrets Manager] -.-> EKS
    EKS -.-> CW[CloudWatch and X-Ray]
```

Notes: S3 event notifications put new documents on SQS; IAM roles for service
accounts (IRSA) instead of static keys; VPC endpoints for S3, Bedrock and
Secrets Manager; Multi-AZ for Aurora/OpenSearch and ElastiCache.

## Azure layout

```mermaid
flowchart LR
    U[Users] --> FD[Front Door and WAF] --> AGW[Application Gateway]
    AGW --> AKS["AKS: rag-api pods"]
    AKS --> RC[(Azure Cache for Redis)]
    AKS --> AIS[(Azure AI Search or PostgreSQL pgvector)]
    AKS --> AOAI[Azure OpenAI]
    AKS --> SB[(Service Bus ingest queue)]
    SB --> WK["AKS: ingestion workers"]
    BL[(Blob Storage raw documents)] --> WK
    WK --> AIS
    KV[Key Vault] -.-> AKS
    AKS -.-> AI[Application Insights and Azure Monitor]
```

Notes: Event Grid on Blob Storage feeds Service Bus; workload identity (Entra ID)
for Azure OpenAI and Key Vault instead of keys where possible; private endpoints
for Azure OpenAI, AI Search and Storage; zone-redundant SKUs for Redis and Search.
`AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` are the ragkit variables when
key auth is used.
