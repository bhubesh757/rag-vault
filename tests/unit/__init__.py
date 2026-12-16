"""rag-vault unit tests: no network, no keys, temp dirs only."""
import os

# Offline for the whole suite: ragkit.tokens must never try to download a tiktoken encoding.
os.environ.setdefault("RAGKIT_OFFLINE", "1")
