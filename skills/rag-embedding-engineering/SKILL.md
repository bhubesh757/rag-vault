---
name: rag-embedding-engineering
description: Chooses, runs and operates embedding models for RAG - OpenAI, Azure OpenAI, Sentence Transformers and Hugging Face models behind one configurable interface, with batching, retries, a SQLite embedding cache, model versioning, dimension validation, re-embedding and migration planning, and in-domain benchmarking. Use when someone asks which embedding model to use, how to generate or cache embeddings, why vectors have the wrong dimension, how to switch embedding models without downtime, how much embedding will cost, or wants to benchmark embedding models on their own queries. Includes embedding_generator.py and embedding_benchmark.py.
---

# RAG embedding engineering

The embedding model defines what "similar" means for your retriever. Choose it
on your own queries, store its name, version and dimension with every vector,
and treat a model change as a migration, because vectors from two models are not
comparable.

## When to use

- Picking an embedding model (hosted vs self-hosted, size, dimension, language)
- Generating embeddings for a corpus with batching, retries and a cache
- Errors like "dimension mismatch", or recall dropping after a model change
- Planning a re-embedding / model migration
- Estimating embedding cost and vector storage

> **Design first for architecture requests.** When asked to design or build a whole RAG
> system, follow the 12-step flow in `rag-architecture-design` (requirements -> pattern ->
> Mermaid diagram -> components -> data flow -> tech choices -> trade-offs -> structure ->
> implement -> test -> evaluate -> improve) before writing code. This skill fills in steps 6 and 9 for embeddings.

## Workflow

1. **Constraints first**: data residency, languages, budget, latency for query
   embedding, max input tokens vs your chunk size.
2. **Shortlist** two to four models from the table below (at least one hosted and
   one open model unless residency rules one out).
3. **Build a labelled set** of at least 50 in-domain queries with relevant chunks
   (reuse the evaluation set from `rag-evaluation-benchmarking`).
4. **Benchmark** with `embedding_benchmark.py`: Recall@k, MRR, latency, and
   storage per model. Leaderboards are tie-breakers only.
5. **Generate** with `embedding_generator.py` (or `get_embedder` in code): batch,
   cache, validate dimensions, write model name/version/dim to metadata.
6. **Operate**: monitor errors and latency; re-embed only changed chunks; plan
   migrations as blue/green (new namespace, evaluate, switch alias).

```mermaid
flowchart LR
    CH[Chunks] --> CA{In cache?}
    CA -->|hit| V[Vectors]
    CA -->|miss| B[Batch of 64]
    B --> P[Provider call with retry and backoff]
    P --> VD[validate_dims]
    VD --> C[(SQLite cache keyed on model, version, text hash)]
    VD --> V
    V --> S[(Vector store with model, version, dim)]
```

## Providers in ragkit

| Name for `get_embedder` / `--provider` | Class | Needs | Notes |
|---|---|---|---|
| `mock` / `hash` | `HashEmbedder(dim=256)` | nothing | Deterministic, offline; for tests and demos |
| `openai` | `OpenAIEmbedder` | `OPENAI_API_KEY` | HTTP via urllib, batched, retries 429/5xx |
| `azure` | `AzureOpenAIEmbedder` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | Deployment name as model |
| `sentence-transformers` | `SentenceTransformerEmbedder` | `sentence-transformers` | Local CPU/GPU; e5/bge/gte/MiniLM |
| `huggingface` | `HuggingFaceEmbedder` | `transformers` | Mean pooling over any HF encoder |

`CachedEmbedder(inner, path)` wraps any of them; `validate_dims(vectors, dim)` raises
on mismatch. Keys never live in files: environment variables only.

## Choosing a model

| Need | Good starting point | Dim | Trade-off |
|---|---|---|---|
| Strong general English, no infra | Hosted small model (e.g. text-embedding-3-small) | 1536 (truncatable) | Per-token cost, data leaves your network |
| Highest hosted quality | Hosted large model (e.g. text-embedding-3-large) | 3072 (truncatable) | 2x storage, higher price |
| Self-hosted, CPU-friendly | all-MiniLM-L6-v2 / bge-small | 384 | Lower quality on long or technical text |
| Self-hosted, strong | bge-base/large, e5-base/large, gte | 768-1024 | Needs GPU for big corpora |
| Multilingual | multilingual-e5, bge-m3 | 1024 | Larger, slower |
| EU or on-prem residency | Any open model on your own hardware, or a regional hosted deployment | - | You run it |

Check: max input tokens >= your chunk size; query/passage prefixes for
asymmetric models (e5: `query: ` / `passage: `); cosine vs dot product
(normalise vectors when in doubt).

## Operational defaults

| Setting | Default | Why |
|---|---|---|
| Batch size | 64 (API), 32 (local GPU) | Fewer calls without hitting request-size limits |
| Retries | 3, exponential backoff, honour `Retry-After` | 429s are normal at backfill time |
| Cache key | (model name, model version, sha256(text)) | A model change never returns stale vectors |
| Metadata on each vector | `embedding_model`, `embedding_version`, `embedding_dim` | Detect mixing and drive migrations |
| Normalisation | L2-normalise, cosine distance | Consistent scores across providers |
| Dimension reduction | Only with Matryoshka-trained models, benchmark first | Storage down, small recall loss |

## Re-embedding and migration

Re-embed only what changed (the ingestion manifest knows). For a model change:

1. Back up the current index (`rag-vector-database`).
2. Create a new namespace/collection for the new model; never mix models in one index.
3. Backfill with the cache enabled; dual-write new documents to both.
4. Evaluate both on the same dataset; cut over by switching the alias/namespace.
5. Keep the old index until the rollback window ends.

Prompt: `embeddings.plan-reembedding-migration`.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| `dimension mismatch` on upsert/search | Model or config changed | `validate_dims`; new namespace for the new model |
| Recall dropped after "upgrading" | Query and docs embedded with different models | Re-embed all or roll back; store model per vector |
| Backfill crawls / 429 errors | No batching or backoff | Batch, backoff, cache, run off-peak |
| Codes and ids not matched | Embeddings blur exact tokens | Hybrid search (`rag-retrieval-optimization`) |
| Long chunks score poorly | Input truncated at the model limit | Smaller chunks; check `token_analyzer.py` |
| Costs creep up | Re-embedding unchanged text | Cache + manifest-based delta ingest |

## Tools

Run from this skill's folder. `--provider mock` works offline with no key.

```bash
# Generate embeddings with batching and a cache, write JSONL vectors
python3 scripts/embedding_generator.py ../../shared/sample_corpus --provider mock --batch 64 --cache runs/emb.db --out runs/vectors.jsonl
# Second run: served from cache
python3 scripts/embedding_generator.py ../../shared/sample_corpus --provider mock --batch 64 --cache runs/emb.db --out runs/vectors.jsonl
# Real providers (keys from environment variables)
python3 scripts/embedding_generator.py ../../shared/sample_corpus --provider openai --model text-embedding-3-small --cache runs/emb.db
python3 scripts/embedding_generator.py ../../shared/sample_corpus --provider sentence-transformers --model all-MiniLM-L6-v2

# Benchmark providers on labelled queries: recall@k, MRR, latency, dims
python3 scripts/embedding_benchmark.py --providers mock --queries data/queries.jsonl --docs ../../shared/sample_corpus --k 5
python3 scripts/embedding_benchmark.py --providers mock,sentence-transformers --queries data/queries.jsonl --docs ../../shared/sample_corpus --k 5
```

Library use:

```python
from ragkit.embeddings import get_embedder
from ragkit.embeddings.cache import CachedEmbedder, validate_dims

emb = CachedEmbedder(get_embedder("mock"), "runs/emb.db")
vectors = emb.embed(["refund window for annual plans"])
validate_dims(vectors, emb.dim)
```

Prompt: `embeddings.select-embedding-model`.

## Connections

- Chunk sizes and token limits: `rag-chunking-engineering`.
- Index type, dimension and storage: `rag-vector-database`.
- Dense + BM25 hybrid when embeddings miss exact terms: `rag-retrieval-optimization`.
- Benchmark datasets and metrics: `rag-evaluation-benchmarking`.
- Model choice in the overall design and cost: `rag-architecture-design`.

## Example prompts

- "Which embedding model should we use for German and English support tickets, hosted in the EU?"
- "Embed this folder with caching so re-runs are free."
- "We get a dimension mismatch error after changing models. What happened and how do we migrate?"
- "Benchmark MiniLM against our current OpenAI embeddings on our 80 labelled queries."
- "How much will it cost to embed 3 million chunks, and how much storage will the vectors need?"

## Further reading

- [references/models-and-versioning.md](references/models-and-versioning.md) - model families, asymmetric prefixes, quantization and Matryoshka, versioning scheme
