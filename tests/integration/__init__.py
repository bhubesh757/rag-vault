"""rag-vault integration tests: full ingest -> query -> evaluate paths, API, CLIs and the installer."""
import os

os.environ.setdefault("RAGKIT_OFFLINE", "1")  # never download tiktoken encodings
