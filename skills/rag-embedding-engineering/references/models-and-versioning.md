# Embedding models, prefixes, compression and versioning

## Model families (check current model cards before choosing)

| Family | Hosting | Typical dims | Notes |
|---|---|---|---|
| OpenAI text-embedding-3 (small, large) | API, Azure OpenAI | 1536 / 3072, truncatable via `dimensions` | Strong general quality; Matryoshka-style truncation |
| Sentence Transformers (all-MiniLM, all-mpnet) | Local | 384 / 768 | Fast baselines; English-centric |
| BGE (bge-small/base/large, bge-m3) | Local | 384-1024 | bge-m3: multilingual, long inputs, sparse + dense output |
| E5 (e5-base/large, multilingual-e5) | Local | 768-1024 | Needs `query: ` / `passage: ` prefixes |
| GTE / Nomic / Jina | Local or API | 768-1024 | Long-context variants exist |

Public leaderboards (for example MTEB) measure average performance over many tasks;
your corpus is one task. Always run `embedding_benchmark.py` on your own labelled set.

## Asymmetric models

Models trained with instructions or prefixes expect them at inference:

| Model | Query | Passage |
|---|---|---|
| e5 family | `query: <text>` | `passage: <text>` |
| bge (v1.5) retrieval | `Represent this sentence for searching relevant passages: <text>` | `<text>` |

Forgetting the prefix silently costs several points of recall. `embed_query` exists
so providers can apply the query-side prefix.

## Compression

| Technique | Storage | Recall impact | When |
|---|---|---|---|
| float16 | / 2 | ~none | Almost always safe for storage |
| int8 scalar quantization | / 4 | small | Large indexes; most engines support it |
| Binary quantization + rescoring | / 32 | moderate without rescoring | Very large indexes, with full-precision rescoring of top candidates |
| Matryoshka truncation (e.g. 3072 -> 1024) | / 3 | small for trained models | Only for models trained for it |

## Versioning scheme

Store with every vector (and in the collection config):

```json
{"embedding_model": "text-embedding-3-small", "embedding_version": "2024-01", "embedding_dim": 1536}
```

- `Embedder.version` is part of the cache key, so bumping it invalidates cached vectors.
- A search must reject query vectors whose model/dim differ from the collection's.
- Name collections or namespaces with the model, e.g. `docs__te3s_1536__v2`, and
  point the application at an alias.

## Cost and throughput rules of thumb

- Hosted APIs: cost = tokens / 1e6 x price; throughput limited by tokens-per-minute quotas.
- Local GPU: a base-size model embeds thousands of short chunks per second on one
  modern GPU; CPU is 10-50x slower. Measure with your chunk length.
- Cache hit rates on re-runs should be > 95%; if not, chunk ids or text normalisation
  are unstable.
