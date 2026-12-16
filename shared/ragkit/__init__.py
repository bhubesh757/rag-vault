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

__all__ = ["Answer", "Chunk", "Citation", "Document", "IngestReport", "RAGConfig", "SearchHit",
           "RagkitError", "MissingDependency", "ConfigError", "IngestionError", "StoreError", "__version__"]
