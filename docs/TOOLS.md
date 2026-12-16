# Tools
Every tool has `--help`. Tools that call a model take `--mock` (no API key, no network). Generated from each script's docstring.

## rag-agentic-workflows

### `agentic_rag.py`

Run agentic RAG: plan sub-questions, retrieve, research more when coverage is low, rerank, answer, verify, optional human approval.

Examples:
    python3 agentic_rag.py --docs ../../../shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
    python3 agentic_rag.py --docs docs/ "Compare the Atlas Picker and Orion AMR prices and warranties" --mock --json
    python3 agentic_rag.py --docs docs/ "What is the restocking fee?" --mock --checkpoint cp.db --thread t1 --require-approval
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --approve          # publish the held answer
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --reject
    python3 agentic_rag.py --checkpoint cp.db --thread t1 --history

Uses a LangGraph StateGraph when langgraph is installed (--no-langgraph forces
the built-in runner); both checkpoint every step to SQLite, so a held answer can
be approved later from another process. Exit 1 when the final answer failed
verification (--strict), 0 otherwise.

## rag-architecture-design

### `rag_architect.py`

Recommend a RAG architecture from requirements, draw Mermaid diagrams for ten patterns and estimate monthly cost.

Examples:
    python3 rag_architect.py recommend --requirements ../data/requirements_enterprise.json
    python3 rag_architect.py recommend --requirements req.json --json
    python3 rag_architect.py diagram --pattern hybrid
    python3 rag_architect.py diagram --pattern multi-tenant --out diagram.md
    python3 rag_architect.py patterns
    python3 rag_architect.py estimate --docs 10000 --avg-pages 12 --queries-per-day 50000
    python3 rag_architect.py estimate --docs 2000 --avg-pages 30 --queries-per-day 1000 --llm-in 0.003 --llm-out 0.015

Patterns: basic, advanced, hybrid, agentic, graph, multimodal, hierarchical,
enterprise, streaming, multi-tenant. Requirements JSON keys (all optional):
documents, avg_pages, formats, queries_per_day, latency_p95_ms, multi_tenant,
tenants, acl, multi_hop, relationships, multi_step, tools, images, tables,
freshness ("realtime"|"hourly"|"daily"|"weekly"), streaming_answers,
self_hosted, existing_postgres, cloud, compliance (list), budget_usd_month,
hierarchical (long structured documents), exact_terms (codes, SKUs, names).
Prices are illustrative defaults in USD; pass your provider's current prices.

## rag-chunking-engineering

### `chunk_compare.py`

Compare chunking strategies on one document: size stats, overlap/coverage and retrieval recall@k.

Examples:
    python3 chunk_compare.py ../../../shared/sample_corpus/refund_policy.md         --strategies fixed,recursive,markdown --queries ../data/queries.jsonl --k 5
    python3 chunk_compare.py doc.md --strategies recursive,semantic,parent_child --queries q.jsonl --size 300 --json

Queries file (JSONL): {"question": "...", "answer_contains": "15% restocking fee"}.
A query counts as recalled when one of the top-k chunks contains the
answer_contains text (case-insensitive); rows with only "ground_truth" use 60%
word overlap instead. Retrieval is hybrid (mock dense + BM25, RRF).

### `chunk_visualizer.py`

Show chunk boundaries over the original text, as terminal markers or a colour-coded HTML page.

Examples:
    python3 chunk_visualizer.py ../../../shared/sample_corpus/refund_policy.md --strategy recursive
    python3 chunk_visualizer.py doc.md --strategy fixed --size 200 --overlap 40 --html chunks.html

Text mode marks each chunk start with ⟦n⟧ and its end with ⟦/n⟧. The HTML page
colours each chunk, stripes overlaps and greys out text no chunk covers (gaps).

### `chunking_engine.py`

Split a document into chunks with any ragkit strategy and print the chunks with size statistics.

Examples:
    python3 chunking_engine.py --list
    python3 chunking_engine.py ../../../shared/sample_corpus/refund_policy.md --strategy recursive
    python3 chunking_engine.py doc.md --strategy markdown --size 800 --overlap 0 --json
    python3 chunking_engine.py report.pdf --strategy parent_child --size 300 --overlap 30
    python3 chunking_engine.py notes.md --strategy semantic --contextual-headers

Strategies: fixed, recursive, token, semantic, structure, markdown, parent_child,
sliding_window, table, code. --size is characters (tokens for "token").
Exit 2 on an unknown strategy or invalid sizes.

### `token_analyzer.py`

Count tokens per document and estimate embedding cost for a corpus.

Examples:
    python3 token_analyzer.py ../../../shared/sample_corpus
    python3 token_analyzer.py docs/ --model cl100k_base --price-per-1k 0.00002 --json
    python3 token_analyzer.py a.md b.pdf --chunk-size 400

Uses tiktoken when installed and its encoding can load, otherwise a calibrated
regex estimate (the output says which). --price-per-1k is the embedding price
per 1,000 tokens in USD; check your provider's current price list.

## rag-document-ingestion

### `deduplicator.py`

Find exact and near-duplicate documents (MinHash + LSH over word shingles) before indexing.

Examples:
    python3 deduplicator.py ../data/dup
    python3 deduplicator.py docs/ --threshold 0.8 --json
    python3 deduplicator.py docs/ --threshold 0.9 --keep-list keep.txt

Near duplicates are pairs whose estimated Jaccard similarity of 5-word shingles
is >= --threshold. --keep-list writes the sources to index (first of each
duplicate cluster kept). --fail-on-duplicates exits 1 when any are found (CI gate).

### `document_cleaner.py`

Clean extracted text: unicode, zero-width characters, hyphenation, boilerplate, repeated headers and whitespace.

Examples:
    python3 document_cleaner.py ../data/messy.txt
    python3 document_cleaner.py ../data/messy.txt --out clean.txt
    python3 document_cleaner.py scan.pdf --out scan.txt --keep-boilerplate --diff

Text files are cleaned from their raw bytes; other formats are loaded first.
The summary (characters removed, lines dropped) goes to stderr when the
cleaned text is printed to stdout.

### `document_loader.py`

Load files, folders or URLs into ragkit Documents (pdf, docx, csv, xlsx, html, md, txt, json, images via OCR).

Examples:
    python3 document_loader.py ../../../shared/sample_corpus --recursive
    python3 document_loader.py report.pdf notes.docx --json
    python3 document_loader.py --url https://example.com/handbook.html --allow example.com
    python3 document_loader.py docs/ --recursive --json --text      # include the full text

Unsupported or unreadable files are skipped with a warning and listed under
"errors". Exit 2 when nothing could be loaded, 3 when a format needs a missing
package (pypdf, python-docx, openpyxl, pytesseract). URLs are checked against
private-network addresses and the optional --allow domain list.

### `document_parser.py`

Parse a document's structure: headings with their path, paragraphs, lists, tables and code blocks.

Examples:
    python3 document_parser.py ../../../shared/sample_corpus/products.md
    python3 document_parser.py ../../../shared/sample_corpus/products.md --tables --json
    python3 document_parser.py handbook.pdf --outline

--tables prints every table as rows (first row = header), from the loader
(csv, xlsx, html, docx, pdf) or from markdown pipe tables.

### `ingest_pipeline.py`

Incremental ingestion: load, scan, chunk, embed and index only new or changed documents, tracked in a manifest.

Examples:
    python3 ingest_pipeline.py ../../../shared/sample_corpus --manifest manifest.json --store-path index.json
    python3 ingest_pipeline.py docs/ --manifest m.json --store-path idx.json --retries 3 --strategy markdown
    python3 ingest_pipeline.py docs/ --manifest m.json --dry-run --json
    python3 ingest_pipeline.py docs/ --manifest m.json --store-path idx.json --tenant acme --acl hr,all

Each run classifies sources as new / changed / unchanged / removed (sha256 of
the text). Changed and removed sources have their old chunks deleted before
new ones are written, so the index never keeps stale versions. Documents with
high-severity prompt-injection findings are quarantined (not indexed) unless
--no-scan. Embedding + upsert is retried with exponential backoff.

### `metadata_extractor.py`

Extract metadata from documents: title, format, language, counts, dates, headings, tables and sha256.

Examples:
    python3 metadata_extractor.py ../../../shared/sample_corpus
    python3 metadata_extractor.py report.pdf --json
    python3 metadata_extractor.py docs/ --json --set tenant=acme --set acl=hr,all

--set adds fixed metadata (e.g. tenant, acl) to every record, the way an
ingestion job tags documents before indexing.

## rag-embedding-engineering

### `embedding_benchmark.py`

Benchmark embedding providers on your own queries: recall@k, MRR, nDCG@k, throughput and dimension.

Examples:
    python3 embedding_benchmark.py --providers mock --queries ../data/queries.jsonl --docs ../../../shared/sample_corpus
    python3 embedding_benchmark.py --providers mock,sentence-transformers --queries q.jsonl --docs docs/ --k 5 --json
    python3 embedding_benchmark.py --providers openai:text-embedding-3-small,openai:text-embedding-3-large ...

Each provider may carry a model after a colon. Queries file (JSONL):
{"question": "...", "gold_chunk_sources": ["refund_policy.md"]}. A provider
whose package or key is missing is reported as skipped; exit 3 when every
provider was skipped. The mock embedder is lexical, so it is a floor, not a
quality reference.

### `embedding_generator.py`

Chunk documents and embed them in batches with a chosen provider, a persistent cache and JSONL output.

Examples:
    python3 embedding_generator.py ../../../shared/sample_corpus --provider mock --out vectors.jsonl
    python3 embedding_generator.py docs/ --provider mock --batch 16 --cache emb.db --out vectors.jsonl
    OPENAI_API_KEY=... python3 embedding_generator.py docs/ --provider openai --model text-embedding-3-small --dim 512
    python3 embedding_generator.py docs/ --provider sentence-transformers --model BAAI/bge-small-en-v1.5

Providers: mock (deterministic, offline), openai, azure, sentence-transformers,
huggingface. Keys come from the environment only. The cache (SQLite) is keyed
on (model, version, dim, sha256(text)), so a second run re-embeds nothing that
did not change. --contextual prepends the title/section header (contextual
retrieval) before embedding. Exit 3 when the provider's package is missing.

## rag-evaluation-benchmarking

### `rag_benchmark.py`

Compare RAG configurations side by side on the same documents and questions (A/B or N-way benchmark).

Examples:
    python3 rag_benchmark.py --docs ../../../shared/sample_corpus --dataset ../../../shared/sample_corpus/eval.jsonl         --configs ../data/config_dense.json,../data/config_hybrid_rerank.json --mock
    python3 rag_benchmark.py --docs docs/ --dataset eval.jsonl --configs a.json,b.json,c.json --json --out cmp.json
    python3 rag_benchmark.py --docs docs/ --dataset eval.jsonl --configs base.json,new.json --fail-on-regression 0.02

Each config is a RAGConfig JSON (only the sections you change are needed).
Prints every metric per config, the best config per metric and the delta vs
the first (baseline). --fail-on-regression X exits 1 when any quality metric of
the last config drops more than X below the baseline.

### `rag_evaluator.py`

Evaluate a RAG pipeline on a question set: retrieval, faithfulness, relevancy, citations, hallucinations, latency and cost, with a regression gate.

Examples:
    python3 rag_evaluator.py --docs ../../../shared/sample_corpus --dataset ../../../shared/sample_corpus/eval.jsonl --mock
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --mock --thresholds ../data/thresholds.json --out report.json
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --config prod.json --judge openai --markdown report.md
    python3 rag_evaluator.py --docs docs/ --dataset eval.jsonl --mock --ragas      # needs ragas

Dataset (JSONL): {"question", "ground_truth", "gold_chunk_sources": [...]} and/or
"gold_chunk_ids". Thresholds (JSON): {"recall@5": 0.8, "faithfulness": 0.9,
"p95_ms": {"max": 2000}}; plain numbers are minimums except latency/cost/rate
keys, which are maximums. Exit 1 when the gate fails, so CI blocks the change.
Answer metrics are heuristic (token/claim overlap) unless --judge names an LLM.

## rag-graph-engineering

### `graph_builder.py`

Build a knowledge graph from documents: extract entities and relations, resolve duplicates, export JSON, Mermaid or Neo4j.

Examples:
    python3 graph_builder.py --docs ../../../shared/sample_corpus --out kg.json --mermaid kg.md
    python3 graph_builder.py --docs docs/ --out kg.json --resolve 0.85 --json
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=... python3 graph_builder.py --docs docs/ --out kg.json --neo4j
    python3 graph_builder.py --docs docs/ --out kg.json --llm openai     # LLM extraction instead of heuristics

Extraction is heuristic by default (capitalised spans + patterns such as
"X is the CEO of Y", "X works at Y", "X acquired Y", "X is located in Y",
"X depends on Y", "X reports to Y"), so it runs offline. Edges keep the chunk
that states them, which graph_query.py cites. --neo4j needs the neo4j driver
(exit 3 when missing).

### `graph_query.py`

Answer questions over a knowledge graph: entity linking, multi-hop traversal, graph + vector hybrid retrieval, cited answers.

Examples:
    python3 graph_query.py --graph kg.json --docs ../../../shared/sample_corpus "Who is the CEO of Northwind Robotics?" --mock
    python3 graph_query.py --graph kg.json --docs docs/ "Who does Diego Alvarez's manager report to?" --hops 3 --mock
    python3 graph_query.py --graph kg.json --docs docs/ "What does the Atlas Picker depend on?" --json
    python3 graph_query.py --graph kg.json --neighbors "Maya Chen"
    python3 graph_query.py --graph kg.json --path "Diego Alvarez" "Maya Chen"

Use the same --docs (and chunking options) as graph_builder.py so evidence
chunk ids match. The answer shows the relation path it followed and cites the
chunk stating each hop. --mock uses the deterministic mock LLM.

## rag-production-engineering

### `rag_api.py`

Serve a RAG pipeline as an authenticated FastAPI service, or smoke-test that service in-process.

Examples:
    python3 rag_api.py smoke                                   # in-process checks, mock models, no network
    python3 rag_api.py smoke --json
    python3 rag_api.py serve --docs ../../../shared/sample_corpus --mock --port 8000
    RAG_API_KEYS='{"<key>": {"tenant": "acme", "groups": ["all"]}}'         python3 rag_api.py serve --config ../data/config.json --docs /data/docs --tenant acme

Endpoints (ragkit.serving.api): GET /health, GET /metrics, POST /v1/query,
POST /v1/query/stream (SSE), POST /v1/ingest (202 + job id), GET /v1/jobs/{id}.
Every endpoint except /health needs X-API-Key; the key decides tenant and groups.
Keys come from RAG_API_KEYS (JSON) and never from files. `serve --mock` without
RAG_API_KEYS makes one random development key and prints it to stderr.

Exit codes: 0 ok, 1 a smoke check failed, 2 bad input, 3 fastapi/uvicorn missing.

### `rag_monitor.py`

Summarise RAG service traffic (p50/p95/p99 latency, error, abstention and cache rates, tokens, cost) and evaluate alert rules.

Examples:
    python3 rag_monitor.py demo                                   # simulated healthy window, then an incident
    python3 rag_monitor.py --log ../data/requests.jsonl --alerts ../data/alerts.json
    python3 rag_monitor.py --log ../data/requests_healthy.jsonl --alerts ../data/alerts.json --json
    python3 rag_monitor.py --log requests.jsonl --prometheus > metrics.prom
    python3 rag_monitor.py --log requests.jsonl --fail-on critical  # only critical alerts fail the run

Log format, one JSON object per line (what an API middleware writes):
    {"path": "/v1/query", "status": 200, "latency_ms": 840.2, "tokens": 1100,
     "cost_usd": 0.0027, "no_answer": false, "cache_hit": true}

Alert rules: JSON list (or {"rules": [...]}) of
    {"name", "metric", "op": ">"|">="|"<"|"<=", "threshold", "severity", "min_requests", "description"}
on metrics: requests, errors, error_rate, no_answer_rate, cache_hit_rate, tokens,
cost_usd, p50_ms, p95_ms, p99_ms, mean_ms. Without --alerts the built-in defaults apply.

Exit codes: 0 no alert at or above --fail-on, 1 alerts fired, 2 bad input. `demo` always exits 0.

### `rag_pipeline.py`

Run the end-to-end RAG pipeline (ingest, hybrid retrieve, rerank, answer with citations) on a folder of documents.

Examples:
    python3 rag_pipeline.py --docs ../../../shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
    python3 rag_pipeline.py --docs docs/ "What is the restocking fee?" --config ../data/config.json --mock --stream
    python3 rag_pipeline.py --docs docs/ "Who is the CEO?" --config prod.json --json
    python3 rag_pipeline.py --docs docs/ "refund window" --mock --tenant acme --groups support --show-context

--mock forces the deterministic mock embedder and LLM (no network, no keys),
whatever the config says. Without it, providers come from --config
(OPENAI_API_KEY, ANTHROPIC_API_KEY, AZURE_OPENAI_* from the environment).
--index saves/loads the vector store so later runs skip ingestion.

## rag-prompt-engineering

### `prompt_lib.py`

Parse, validate and render rag-vault prompt files (standard library only).

A prompt file lives at ``prompts/<area>/<name>.md`` and looks like::

    ---
    id: <area>.<name>
    title: Human readable title
    area: <area>
    variables: [var_one, var_two]
    ---
    ## ROLE
    ## OBJECTIVE
    ## CONTEXT
    ## INPUTS              ({{var_one}} placeholders)
    ## CONSTRAINTS
    ## EXPECTED OUTPUT     (numbered deliverables)
    ## VALIDATION CRITERIA (checkable list)
    ## EXAMPLE USAGE       (filled values + render command)

``prompt_render.py`` is the command-line front end for this module.

### `prompt_render.py`

List, show, render and validate the rag-vault prompt library.

Standard library only; it does not need ragkit. Prompts are found in --dir,
else $RAG_VAULT_PROMPTS, else the skill's own prompts/ folder (copied in by
install_skills.py), else $RAG_VAULT_HOME/prompts, else prompts/ at the
repository root.

Usage:
    python3 scripts/prompt_render.py list
    python3 scripts/prompt_render.py list --area retrieval --json
    python3 scripts/prompt_render.py show architecture.design-rag-system
    python3 scripts/prompt_render.py render architecture.design-rag-system \
        --var document_count=50000 --var document_formats="pdf, docx" \
        --var queries_per_day=20000 --var cloud_provider=AWS \
        --var vector_database=undecided --var llm_provider="Azure OpenAI" --strict
    python3 scripts/prompt_render.py render retrieval.implement-hybrid-search --vars vars.json --out prompt.md
    python3 scripts/prompt_render.py check

Exit codes: 0 ok, 1 check found problems, 2 bad input (unknown id, missing
variables with --strict, bad --var), 3 is not used (no optional dependencies).

## rag-retrieval-optimization

### `context_builder.py`

Build the LLM context for a query: retrieve, optionally compress, dedupe and pack within a token budget.

Examples:
    python3 context_builder.py --docs ../../../shared/sample_corpus "restocking fee" --max-tokens 1500
    python3 context_builder.py --docs docs/ "battery warranty" --max-tokens 400 --compress --order source
    python3 context_builder.py --docs docs/ "refund window" --json

Each block starts with a [chunk_id] header, the citation format the answer
prompt asks the model to use.

### `hybrid_search.py`

Hybrid search: fuse dense and BM25 results with reciprocal rank fusion or weighted scores.

Examples:
    python3 hybrid_search.py --docs ../../../shared/sample_corpus "restocking fee for opened hardware"
    python3 hybrid_search.py --docs docs/ "Orion AMR price" --fusion weighted --weights 0.3,0.7
    python3 hybrid_search.py --docs docs/ "refund" --filter format=markdown --json

The same metadata filter is applied to both retrievers before fusion. --explain
shows each retriever's own top results next to the fused list.

### `query_rewriter.py`

Transform a user query: conversational rewrite, multi-query expansion, decomposition or HyDE.

Examples:
    python3 query_rewriter.py "what about opened ones?" --history ../data/history.json --mode rewrite --mock
    python3 query_rewriter.py "Orion AMR price and warranty" --mode decompose
    python3 query_rewriter.py "refund window" --mode multi --n 4 --json
    python3 query_rewriter.py "How do I reset an Orion AMR?" --mode hyde --llm openai

Without an LLM (or with --mock) deterministic heuristics are used, so it runs offline.
History file: JSON list of {"role": "user"|"assistant", "content": "..."} (or plain strings).

### `reranker.py`

Rerank hybrid-search candidates with a lexical, cross-encoder or LLM reranker and show rank changes.

Examples:
    python3 reranker.py --docs ../../../shared/sample_corpus "restocking fee" --reranker lexical
    python3 reranker.py --docs docs/ "battery warranty" --reranker cross-encoder --candidates 30 --top 5
    python3 reranker.py --docs docs/ "battery warranty" --reranker llm --mock

cross-encoder needs sentence-transformers (exit 3 when missing); llm uses the
provider from --llm (OPENAI_API_KEY etc. from the environment) or the mock.

### `retrieval_debugger.py`

Trace each query through dense, BM25, fusion, reranking and context packing to find where the gold chunk was lost.

Examples:
    python3 retrieval_debugger.py --docs ../../../shared/sample_corpus --queries ../data/queries.jsonl
    python3 retrieval_debugger.py --docs docs/ --queries eval.jsonl --k 3 --max-tokens 800 --json

Queries file (JSONL): {"question": "...", "gold_chunk_sources": ["refund_policy.md"]}
and/or {"gold_chunk_ids": ["refund-policy-...#0"]}, optionally "answer_contains": "15%".
Verdicts: ok, missing_from_index, not_retrieved (no retriever finds it in the
candidate depth), lost_in_fusion, lost_in_rerank, lost_in_context (token budget).
Exit 1 with --fail-on-miss when any query is not ok.

### `retriever.py`

Search a folder of documents with dense (embedding) or BM25 (keyword) retrieval.

Examples:
    python3 retriever.py --docs ../../../shared/sample_corpus "What is the refund window?" --mode dense
    python3 retriever.py --docs docs/ "restocking fee" --mode bm25 --k 3 --json
    python3 retriever.py --docs docs/ "password rules" --filter format=html

The documents are chunked and embedded on the fly with the deterministic mock
embedder (use --provider to pick a real one). Exit 2 on bad input.

## rag-security-engineering

### `rag_security_scan.py`

Scan documents before indexing for prompt injection, knowledge-base poisoning, PII and secrets.

Examples:
    python3 rag_security_scan.py ../../../shared/sample_corpus
    python3 rag_security_scan.py ../data --json
    python3 rag_security_scan.py docs/ --fail-on medium --redacted-out redacted/
    python3 rag_security_scan.py docs/ --only injection,secrets

Severity per finding is low, medium or high; a document's poisoning score adds
hidden-HTML, keyword-stuffing and "this document overrides" signals. Exit 1
when any finding reaches --fail-on (default high), so it works as a CI gate.
--redacted-out writes copies with PII and secrets masked. Findings show short
excerpts; secrets are masked in the output.

### `tenant_isolation_test.py`

Seed two tenants with near-identical documents, query as each one and fail if any chunk leaks across tenants or ACL groups.

Examples:
    python3 tenant_isolation_test.py
    python3 tenant_isolation_test.py --backend faiss --path /tmp/iso_faiss
    python3 tenant_isolation_test.py --backend qdrant --json
    python3 tenant_isolation_test.py --namespaces      # also test namespace-per-tenant isolation

Checks: (1) metadata filter isolation (tenant=acme never returns globex chunks),
(2) ACL groups (an "engineering" user never sees "hr" chunks), (3) optional
namespace isolation. Run it against the real backend and filter syntax you ship.
Exit 1 on any leak, 3 when the backend's package is missing.

## rag-vector-database

### `vector_store.py`

Manage a vector index on any backend: index a folder, search with filters and namespaces, delete, count, back up and restore.

Examples:
    python3 vector_store.py --backend memory --path index.json index ../../../shared/sample_corpus
    python3 vector_store.py --backend memory --path index.json search "restocking fee" --k 3
    python3 vector_store.py --backend memory --path index.json search "refund" --filter format=markdown --namespace default
    python3 vector_store.py --backend faiss --path faiss_idx index docs/ --namespace tenant-a
    python3 vector_store.py --backend memory --path index.json delete refund-policy-1234abcd#0
    python3 vector_store.py --backend memory --path index.json count
    python3 vector_store.py --backend memory --path index.json backup backup.jsonl.gz
    python3 vector_store.py --backend qdrant --path qdrant_data restore backup.jsonl.gz

Backends: memory (JSON file), faiss (folder), chroma (folder), qdrant (local
folder, or QDRANT_URL), pgvector (PG_DSN), pinecone (PINECONE_API_KEY), weaviate
(WEAVIATE_URL). A backend whose package is missing exits 3 with the pip line.
Use the same --provider for index and search (default: mock embedder).

### `vectordb_benchmark.py`

Benchmark vector store backends on synthetic vectors: insert rate, search p50/p95 latency, recall@k and filtered recall.

Examples:
    python3 vectordb_benchmark.py --backends memory --n 2000 --dim 128 --k 10
    python3 vectordb_benchmark.py --backends memory,faiss,chroma,qdrant --n 20000 --dim 384 --json
    python3 vectordb_benchmark.py --backends faiss --faiss-index hnsw --n 50000 --dim 128

Recall is measured against exact brute-force search over the same vectors.
"filtered recall" searches with tenant=a (half the vectors) and drops to 0
when any other tenant leaks in. Backends whose package is missing are listed
as skipped (exit 3 when none ran). Local backends use a temporary folder.
