"""ragkit: production RAG engineering toolkit behind the rag-vault skills.

Core needs only pydantic. Heavy backends (numpy, faiss, chroma, qdrant, LangGraph,
FastAPI, ...) are imported lazily by the modules that use them.

    from ragkit.pipeline import RAGPipeline
    rag = RAGPipeline.mock()
    rag.ingest(["docs/"])
    print(rag.query("What is the refund window?").answer)
"""
from .errors import ConfigError, IngestionError, MissingDependency, RagkitError, StoreError
from .models import Answer, Chunk, Citation, Document, IngestReport, RAGConfig, SearchHit

__version__ = "1.0.0"


def __getattr__(name: str):  # noqa: ANN202 - lazy so `import ragkit` stays light
    if name == "RAGPipeline":
        from .pipeline import RAGPipeline
        return RAGPipeline
    raise AttributeError(f"module 'ragkit' has no attribute {name!r}")


__all__ = ["RAGPipeline", "Answer", "Chunk", "Citation", "Document", "IngestReport", "RAGConfig", "SearchHit",
           "RagkitError", "MissingDependency", "ConfigError", "IngestionError", "StoreError", "__version__"]
