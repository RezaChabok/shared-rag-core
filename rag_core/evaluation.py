"""Small, dependency-free metrics for judged retrieval benchmarks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from math import log2
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate a versioned JSON retrieval dataset."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("could not read retrieval evaluation dataset") from exc
    return validate_dataset(value)


def validate_dataset(value: Any) -> dict[str, Any]:
    """Validate the shared v1 dataset contract and return a plain copy."""
    if not isinstance(value, Mapping):
        raise ValueError("dataset must be a JSON object")
    version = value.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("dataset version must be 1")
    if not isinstance(value.get("dataset_id"), str) or not value["dataset_id"].strip():
        raise ValueError("dataset_id must be a non-empty string")

    documents = value.get("documents")
    queries = value.get("queries")
    if not isinstance(documents, list) or not isinstance(queries, list) or not queries:
        raise ValueError("dataset must contain document and non-empty query lists")

    document_ids: set[str] = set()
    for document in documents:
        if not isinstance(document, Mapping):
            raise ValueError("each document must be an object")
        document_id = document.get("id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("each document id must be a non-empty string")
        if document_id in document_ids:
            raise ValueError(f"duplicate document id: {document_id}")
        document_ids.add(document_id)

    query_ids: set[str] = set()
    for query in queries:
        if not isinstance(query, Mapping):
            raise ValueError("each query must be an object")
        query_id = query.get("id")
        text = query.get("text")
        category = query.get("category")
        relevant = query.get("relevant")
        answerable = query.get("answerable")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in query_ids:
            raise ValueError("query ids must be non-empty and unique")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"query {query_id} must have non-empty text")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"query {query_id} must have a non-empty category")
        if not isinstance(relevant, Mapping):
            raise ValueError(f"query {query_id} relevant must be an object")
        if not isinstance(answerable, bool):
            raise ValueError(f"query {query_id} answerable must be boolean")
        if answerable != bool(relevant):
            raise ValueError(f"query {query_id} answerable must match its relevance labels")
        for document_id, grade in relevant.items():
            if document_id not in document_ids:
                raise ValueError(f"query {query_id} references unknown document: {document_id}")
            if isinstance(grade, bool) or not isinstance(grade, int) or not 1 <= grade <= 3:
                raise ValueError(f"query {query_id} relevance grades must be integers from 1 to 3")
        query_ids.add(query_id)

    return dict(value)


def evaluate_rankings(
    dataset: Mapping[str, Any],
    rankings: Mapping[str, Sequence[str]],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute macro Recall, MRR, nDCG and empty-result rates.

    Recall, MRR and nDCG average only over answerable queries. Empty-result
    rates average only over queries explicitly marked unanswerable. Duplicate
    result IDs are ignored after their first occurrence.
    """
    dataset = validate_dataset(dataset)
    if not isinstance(ks, Sequence) or isinstance(ks, (str, bytes)) or not ks:
        raise ValueError("ks must be a non-empty sequence of positive integers")
    normalized_ks: list[int] = []
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("ks must contain only positive integers")
        if k not in normalized_ks:
            normalized_ks.append(k)
    if not isinstance(rankings, Mapping):
        raise ValueError("rankings must map query IDs to ordered document IDs")
    if any(not isinstance(query_id, str) for query_id in rankings):
        raise ValueError("ranking query IDs must be strings")

    queries = dataset["queries"]
    expected_ids = {query["id"] for query in queries}
    if set(rankings) != expected_ids:
        missing = sorted(expected_ids - set(rankings))
        extra = sorted(set(rankings) - expected_ids)
        raise ValueError(f"rankings query IDs mismatch (missing={missing}, extra={extra})")

    valid_document_ids = {document["id"] for document in dataset["documents"]}
    per_query: dict[str, Any] = {}
    categories: dict[str, list[dict[str, Any]]] = {}
    for query in queries:
        query_id = query["id"]
        ranking = rankings[query_id]
        if not isinstance(ranking, Sequence) or isinstance(ranking, (str, bytes)):
            raise ValueError(f"ranking for {query_id} must be a sequence")
        unique_ranking: list[str] = []
        seen: set[str] = set()
        for document_id in ranking:
            if not isinstance(document_id, str) or document_id not in valid_document_ids:
                raise ValueError(f"ranking for {query_id} contains an unknown document ID")
            if document_id not in seen:
                unique_ranking.append(document_id)
                seen.add(document_id)

        labels: Mapping[str, int] = query["relevant"]
        metrics: dict[str, float] = {}
        for k in normalized_ks:
            top = unique_ranking[:k]
            if query["answerable"]:
                relevant_count = len(labels)
                hits = sum(document_id in labels for document_id in top)
                metrics[f"recall@{k}"] = hits / relevant_count
                first_relevant = next(
                    (rank for rank, document_id in enumerate(top, 1) if document_id in labels),
                    None,
                )
                metrics[f"mrr@{k}"] = 1 / first_relevant if first_relevant else 0.0
                metrics[f"ndcg@{k}"] = _ndcg(top, labels, k)
            else:
                metrics[f"empty@{k}"] = 1.0 if not top else 0.0

        item = {
            "category": query["category"],
            "answerable": query["answerable"],
            "metrics": metrics,
        }
        per_query[query_id] = item
        categories.setdefault(query["category"], []).append(item)

    aggregate = _aggregate(per_query.values(), normalized_ks)
    category_results = {
        category: _aggregate(items, normalized_ks)
        for category, items in sorted(categories.items())
    }
    return {
        "dataset_id": dataset["dataset_id"],
        "version": dataset["version"],
        "query_count": len(queries),
        "answerable_count": sum(query["answerable"] for query in queries),
        "unanswerable_count": sum(not query["answerable"] for query in queries),
        "metrics": aggregate["metrics"],
        "by_category": category_results,
        "per_query": per_query,
    }


def _ndcg(ranking: Sequence[str], labels: Mapping[str, int], k: int) -> float:
    gains = [
        (2 ** labels[document_id] - 1) / _log2(rank + 1)
        for rank, document_id in enumerate(ranking[:k], 1)
        if document_id in labels
    ]
    ideal_grades = sorted(labels.values(), reverse=True)[:k]
    ideal = sum(
        (2 ** grade - 1) / _log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, 1)
    )
    return sum(gains) / ideal if ideal else 0.0


def _log2(value: int) -> float:
    # log2 is exact enough for these small integer ranks and avoids extra imports.
    return log2(value)


def _aggregate(items: Any, ks: Sequence[int]) -> dict[str, Any]:
    rows = list(items)
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    metrics: dict[str, float | None] = {}
    for k in ks:
        for name in ("recall", "mrr", "ndcg"):
            key = f"{name}@{k}"
            values = [row["metrics"][key] for row in answerable]
            metrics[key] = sum(values) / len(values) if values else None
        key = f"empty@{k}"
        values = [row["metrics"][key] for row in unanswerable]
        metrics[key] = sum(values) / len(values) if values else None
    return {
        "query_count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "metrics": metrics,
    }
