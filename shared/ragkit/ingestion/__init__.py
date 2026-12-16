"""Document ingestion: loaders, structure parsing, metadata, cleaning, dedup, manifests."""
from .cleaner import clean_text
from .dedup import dedupe, exact_duplicates, near_duplicates
from .loaders import LOADERS, load_file, load_path, load_url
from .manifest import IngestManifest, with_retry
from .metadata import extract_metadata
from .parser import Section, extract_tables, parse_structure

__all__ = ["LOADERS", "load_path", "load_file", "load_url", "parse_structure", "extract_tables", "Section",
           "extract_metadata", "clean_text", "exact_duplicates", "near_duplicates", "dedupe",
           "IngestManifest", "with_retry"]
