"""Lightweight shared primitives for local, source-cited RAG retrieval."""

from .chunking import TextChunk, WHITESPACE_CHUNKER_VERSION, chunk_text
from .normalization import NORMALIZATION_VERSION, normalize_search_text
from .retrieval import (
    build_fts5_query,
    extract_query_terms,
    hybrid_search,
    reciprocal_rank_fusion,
)

__all__ = [
    "NORMALIZATION_VERSION",
    "TextChunk",
    "WHITESPACE_CHUNKER_VERSION",
    "build_fts5_query",
    "chunk_text",
    "extract_query_terms",
    "hybrid_search",
    "normalize_search_text",
    "reciprocal_rank_fusion",
]
