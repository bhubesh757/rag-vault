# Deploying the RAG API on AWS ECS Fargate

1. **Image**: build with `templates/Dockerfile` and push to ECR
   (`aws ecr create-repository --repository-name rag-api`, then `docker push <account>.dkr.ecr.<region>.amazonaws.com/rag-api:<git-sha>`).
2. **Secrets**: store `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `RAG_API_KEYS` in AWS Secrets Manager.
   Reference them in the task definition under `containerDefinitions[].secrets` (`valueFrom` = secret ARN);
   grant the *task execution role* `secretsmanager:GetSecretValue` on those ARNs only.
3. **Task definition**: 1 vCPU / 2 GB to start, port 8000, health check `CMD-SHELL python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"`,
   logs to CloudWatch with the `awslogs` driver, read-only root filesystem.
4. **Service**: Fargate service in private subnets behind an Application Load Balancer (HTTPS listener, ACM cert,
   target group health check `/health`). Minimum 2 tasks across 2 AZs.
5. **Data stores**: ElastiCache for Redis (`REDIS_URL`), and Qdrant Cloud / self-hosted Qdrant on ECS with EFS,
   or Amazon OpenSearch Serverless (vector) / Aurora PostgreSQL with pgvector (`PG_DSN`).
6. **Scaling**: Application Auto Scaling target tracking on `ECSServiceAverageCPUUtilization` 65% and on ALB
   `RequestCountPerTarget`; scale ingestion workers separately from the query API.
7. **Observability**: scrape `/metrics` with Amazon Managed Prometheus (ADOT sidecar); alarms on p95 latency,
   5xx rate, "I don't know" rate and LLM cost per hour.
8. **Network egress**: allow outbound only to the LLM/embedding provider endpoints (VPC endpoints or NAT + egress rules).
