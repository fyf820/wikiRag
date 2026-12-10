"""Document parsing and chunking strategies."""

from .baseline import chunk_text
from .chunker import chunk_document, iter_documents

__all__ = ["chunk_text", "chunk_document", "iter_documents"]
