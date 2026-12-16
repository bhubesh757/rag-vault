# Deploying the RAG API on Azure Container Apps

1. **Image**: push to Azure Container Registry: `az acr build -r <registry> -t rag-api:<git-sha> -f skills/rag-production-engineering/templates/Dockerfile .`
2. **Secrets**: keep `AZURE_OPENAI_API_KEY` and `RAG_API_KEYS` in Azure Key Vault; give the container app a
   managed identity with `Key Vault Secrets User` and reference them as Key Vault secrets
   (`az containerapp secret set --secrets openai-key=keyvaultref:<secret-uri>,identityref:<identity-id>`),
   then map to env vars with `secretref:openai-key`. Prefer Entra ID auth to Azure OpenAI over keys where possible.
3. **App**: `az containerapp create --name rag-api --resource-group <rg> --environment <env> --image <registry>.azurecr.io/rag-api:<git-sha> --target-port 8000 --ingress external --min-replicas 2 --max-replicas 20 --cpu 1.0 --memory 2.0Gi`
   with env `AZURE_OPENAI_ENDPOINT`, `REDIS_URL`, `QDRANT_URL`.
4. **Probes**: liveness and readiness on HTTP `/health`, port 8000.
5. **Scaling**: HTTP scale rule (`--scale-rule-http-concurrency 50`); run ingestion as a separate Container Apps Job
   triggered by a queue (Azure Service Bus or Storage Queue) or on a schedule.
6. **Data stores**: Azure Cache for Redis, Azure AI Search (vector + BM25 hybrid) or Qdrant on Container Apps
   with Azure Files, or Azure Database for PostgreSQL Flexible Server with pgvector.
7. **Observability**: Application Insights / Azure Monitor managed Prometheus scraping `/metrics`;
   alerts on p95 latency, error rate and token spend.
8. **Network**: put the environment in a VNet, use private endpoints for Azure OpenAI, Redis and the vector store.
