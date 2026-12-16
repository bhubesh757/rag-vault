# rag-vault prompt library

Reusable, parameterised prompts for RAG engineering work. Paste a rendered prompt
into Claude, ChatGPT or a Codex agent. Each prompt tells the model which rag-vault
tools to run to check its own answer.

## Use a prompt

```bash
# list everything, or one area
python3 skills/rag-prompt-engineering/scripts/prompt_render.py list
python3 skills/rag-prompt-engineering/scripts/prompt_render.py list --area retrieval

# read a prompt as written
python3 skills/rag-prompt-engineering/scripts/prompt_render.py show retrieval.implement-hybrid-search

# fill the {{variables}}; --strict fails (exit 2) if one is missing
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render architecture.design-rag-system \
  --var document_count=250000 --var document_formats="PDF, DOCX" --var queries_per_day=40000 \
  --var cloud_provider=Azure --var vector_database=undecided --var llm_provider="Azure OpenAI" --strict

# or keep the values in a JSON file and write the result to a file
python3 skills/rag-prompt-engineering/scripts/prompt_render.py render retrieval.construct-context \
  --vars my-vars.json --out prompt.md

# validate the whole library (run in CI)
python3 skills/rag-prompt-engineering/scripts/prompt_render.py check
```

`render` prints the prompt sections (ROLE through VALIDATION CRITERIA). Add
`--include-example` to keep the EXAMPLE USAGE section.

## Index

| Area | Prompt id | Title | Variables |
|---|---|---|---|
| architecture | [`architecture.design-rag-system`](architecture/design-rag-system.md) | Design a production RAG system | document_count, document_formats, queries_per_day, cloud_provider, vector_database, llm_provider |
| ingestion | [`ingestion.build-ingestion-pipeline`](ingestion/build-ingestion-pipeline.md) | Build a document ingestion pipeline | source_systems, document_formats, corpus_size, update_frequency, metadata_fields, language |
| chunking | [`chunking.select-chunking-strategy`](chunking/select-chunking-strategy.md) | Select and tune a chunking strategy | document_types, sample_document, typical_questions, embedding_model, context_budget_tokens |
| embeddings | [`embeddings.select-embedding-model`](embeddings/select-embedding-model.md) | Select an embedding model | domain, languages, corpus_size_chunks, latency_budget_ms, data_residency, candidate_models |
| embeddings | [`embeddings.plan-reembedding-migration`](embeddings/plan-reembedding-migration.md) | Plan a zero-downtime re-embedding migration | current_model, target_model, vector_database, chunk_count, max_downtime |
| vector-database | [`vector-database.select-vector-database`](vector-database/select-vector-database.md) | Select a vector database | vector_count, dimensions, filter_requirements, tenancy_model, ops_preference, existing_stack |
| retrieval | [`retrieval.optimize-retrieval`](retrieval/optimize-retrieval.md) | Optimize retrieval quality | current_pipeline, baseline_metrics, failing_queries, latency_budget_ms, corpus_description |
| retrieval | [`retrieval.implement-hybrid-search`](retrieval/implement-hybrid-search.md) | Implement hybrid (BM25 + dense) search | vector_database, language, query_examples, filter_fields, framework |
| retrieval | [`retrieval.construct-context`](retrieval/construct-context.md) | Construct the LLM context from retrieved chunks | llm_model, context_window_tokens, answer_style, retrieved_chunk_count, document_types |
| retrieval | [`retrieval.generate-citations`](retrieval/generate-citations.md) | Generate verifiable citations in RAG answers | llm_provider, citation_format, ui_surface, source_types |
| reranking | [`reranking.implement-reranking`](reranking/implement-reranking.md) | Implement a reranking stage | first_stage_retriever, candidate_count, final_k, latency_budget_ms, hosting, reranker_candidates |
| graph-rag | [`graph-rag.build-graph-rag`](graph-rag/build-graph-rag.md) | Build a Graph RAG system | domain, entity_types, relation_types, example_multihop_questions, graph_store |
| agentic-rag | [`agentic-rag.design-agentic-rag`](agentic-rag/design-agentic-rag.md) | Design an agentic RAG workflow | use_case, tools_available, question_examples, approval_policy, latency_budget_s |
| evaluation | [`evaluation.build-evaluation-suite`](evaluation/build-evaluation-suite.md) | Build a RAG evaluation suite and regression gate | system_description, existing_data, quality_targets, release_process, budget_per_run |
| optimization | [`optimization.reduce-hallucinations`](optimization/reduce-hallucinations.md) | Reduce hallucinations in a RAG system | hallucination_examples, current_prompt, llm_model, retrieval_setup, faithfulness_baseline |
| optimization | [`optimization.optimize-performance`](optimization/optimize-performance.md) | Optimize RAG latency and cost | current_latency_breakdown, traffic_profile, monthly_cost, slo_targets, infrastructure |
| debugging | [`debugging.debug-rag-pipeline`](debugging/debug-rag-pipeline.md) | Debug a wrong or missing RAG answer | question, wrong_answer, expected_answer, expected_source, retrieved_chunks, pipeline_config |
| security | [`security.security-review`](security/security-review.md) | Security review of a RAG system | system_overview, data_classification, tenancy_model, tools_and_actions, compliance_requirements |
| security | [`security.prompt-injection-red-team`](security/prompt-injection-red-team.md) | Red-team a RAG system for prompt injection and poisoning | system_prompt_summary, ingestion_sources, tools_and_actions, sensitive_assets |
| deployment | [`deployment.deploy-to-production`](deployment/deploy-to-production.md) | Deploy a RAG system to production | cloud_provider, traffic_profile, tenancy_model, slo_targets, team_tooling |

### The fifteen core tasks

| Task | Prompt |
|---|---|
| RAG system architecture design | `architecture.design-rag-system` |
| Document ingestion pipeline development | `ingestion.build-ingestion-pipeline` |
| Chunking strategy selection | `chunking.select-chunking-strategy` |
| Embedding model selection | `embeddings.select-embedding-model` |
| Vector database selection | `vector-database.select-vector-database` |
| Retrieval optimization | `retrieval.optimize-retrieval` |
| Hybrid search implementation | `retrieval.implement-hybrid-search` |
| Reranking implementation | `reranking.implement-reranking` |
| Context construction | `retrieval.construct-context` |
| Citation generation | `retrieval.generate-citations` |
| Hallucination reduction | `optimization.reduce-hallucinations` |
| RAG debugging | `debugging.debug-rag-pipeline` |
| RAG performance optimization | `optimization.optimize-performance` |
| RAG security review | `security.security-review` |
| Production deployment | `deployment.deploy-to-production` |

## Prompt format

Every prompt is `prompts/<area>/<name>.md` with id `<area>.<name>`:

```markdown
---
id: retrieval.implement-hybrid-search
title: Implement hybrid (BM25 + dense) search
area: retrieval
variables: [vector_database, language]
skills: [rag-retrieval-optimization]      # optional: related skills
---
## ROLE
## OBJECTIVE
## CONTEXT
## INPUTS                (each variable as a {{placeholder}})
## CONSTRAINTS
## EXPECTED OUTPUT       (numbered deliverables)
## VALIDATION CRITERIA   (checkable list)
## EXAMPLE USAGE         (example values + the render command)
```

`prompt_render.py check` enforces: frontmatter keys (`id`, `title`, `area`,
`variables`; optional `version`, `tags`, `skills`, `description`), id = area +
file name, the eight sections present once and in order, declared variables equal
used variables, every variable shown in INPUTS, a numbered EXPECTED OUTPUT, a
list in VALIDATION CRITERIA, an example value for every variable and the render
command in EXAMPLE USAGE, and unique ids.

## Writing a new prompt

1. Copy the closest existing prompt into the right area folder and rename it.
2. Keep ROLE specific (seniority, what they care about) and OBJECTIVE to one outcome.
3. In CONTEXT, name the ragkit modules and the exact CLI commands that verify the work.
4. Make CONSTRAINTS opinionated: defaults, limits, what is forbidden.
5. Make each VALIDATION CRITERIA line something a reviewer can check in a minute.
6. Run `prompt_render.py check` and render it once with the example values.
