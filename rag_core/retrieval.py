"""Retriever-independent ranking helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .normalization import normalize_search_text


_QUERY_TERM_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def extract_query_terms(
    query: str,
    *,
    max_characters: int = 512,
    max_terms: int = 32,
) -> list[str]:
    """Normalize and bound literal search terms shared by all backends."""
    if not isinstance(query, str) or not query.strip() or len(query) > max_characters:
        raise ValueError(f"query must contain 1–{max_characters} characters")
    if isinstance(max_terms, bool) or not isinstance(max_terms, int) or max_terms < 1:
        raise ValueError("max_terms must be a positive integer")
    terms = _QUERY_TERM_RE.findall(normalize_search_text(query))
    if not terms:
        raise ValueError("query must contain searchable letters or digits")
    if len(terms) > max_terms:
        raise ValueError(f"query may contain at most {max_terms} terms")
    return terms


def build_fts5_query(
    query: str,
    *,
    max_characters: int = 512,
    max_terms: int = 32,
) -> str:
    """Build a literal AND query; user input never becomes FTS syntax."""
    terms = extract_query_terms(
        query, max_characters=max_characters, max_terms=max_terms
    )
    return " AND ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def _identity(result: Mapping[str, Any]) -> tuple[Any, Any]:
    return result.get("namespace"), result.get("id")


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Mapping[str, Any]]],
    *,
    limit: int,
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    """Combine ranked candidate lists without comparing incompatible scores."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if (
        isinstance(rank_constant, bool)
        or not isinstance(rank_constant, int)
        or rank_constant < 0
    ):
        raise ValueError("rank_constant must be a non-negative integer")

    merged: dict[tuple[Any, Any], dict[str, Any]] = {}
    first_seen: dict[tuple[Any, Any], int] = {}
    insertion_order = 0
    for retriever_index, results in enumerate(result_lists):
        seen_in_list: set[tuple[Any, Any]] = set()
        for rank, result in enumerate(results, start=1):
            identity = _identity(result)
            if identity[1] is None or identity in seen_in_list:
                continue
            seen_in_list.add(identity)
            if identity not in merged:
                merged[identity] = dict(result)
                merged[identity]["rrf_score"] = 0.0
                merged[identity]["retriever_ranks"] = []
                first_seen[identity] = insertion_order
                insertion_order += 1
            merged[identity]["rrf_score"] += 1.0 / (rank_constant + rank)
            merged[identity]["retriever_ranks"].append(
                {"retriever": retriever_index, "rank": rank}
            )

    ranked = sorted(
        merged.values(),
        key=lambda result: (
            -result["rrf_score"],
            first_seen[_identity(result)],
        ),
    )
    for rank, result in enumerate(ranked[:limit], start=1):
        result["rank"] = rank
    return ranked[:limit]


def hybrid_search(
    query: str,
    *,
    lexical_search: Callable[[str, int], Sequence[Mapping[str, Any]]],
    dense_search: Callable[[str, int], Sequence[Mapping[str, Any]]] | None = None,
    limit: int = 5,
    candidate_limit: int = 50,
) -> list[dict[str, Any]]:
    """Run shared lexical retrieval and optionally fuse dense candidates.

    Backends own their storage and authorization filters. They must return
    stable namespaced IDs and source-bound citations. RRF keeps unlike score
    scales (such as BM25 and cosine distance) out of direct arithmetic.
    """
    for name, value in (("limit", limit), ("candidate_limit", candidate_limit)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    lexical = list(lexical_search(query, candidate_limit if dense_search else limit))
    if dense_search is None:
        results = [dict(result) for result in lexical[:limit]]
        for rank, result in enumerate(results, start=1):
            result.setdefault("rank", rank)
            result.setdefault("retrieval_mode", "lexical")
        return results
    dense = list(dense_search(query, candidate_limit))
    results = reciprocal_rank_fusion([lexical, dense], limit=limit)
    for result in results:
        result["retrieval_mode"] = "hybrid"
    return results
