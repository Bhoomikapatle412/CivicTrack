"""Page-grounded retrieval metrics for manually labelled evaluation cases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def calculate_metrics(
    results: Sequence[dict[str, Any]],
    relevant_pages: Sequence[int],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute Precision@K, page-coverage Recall@K, and MRR@K."""
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    gold_pages = {page for page in relevant_pages}
    if not gold_pages:
        raise ValueError("relevant_pages must contain at least one page.")
    if any(not isinstance(page, int) or page <= 0 for page in gold_pages):
        raise ValueError("Relevant page numbers must be positive integers.")

    top_results = list(results[:k])
    relevant_ranks: list[int] = []
    covered_pages: set[int] = set()

    for rank, result in enumerate(top_results, start=1):
        pages = set(result.get("page_numbers") or [])
        matched_pages = pages.intersection(gold_pages)
        if matched_pages:
            relevant_ranks.append(rank)
            covered_pages.update(matched_pages)

    precision = len(relevant_ranks) / k
    recall = len(covered_pages) / len(gold_pages)
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
    }


def aggregate_metrics(
    rows: Sequence[dict[str, float]],
) -> dict[str, float]:
    """Return macro-averaged metrics across evaluation questions."""
    if not rows:
        raise ValueError("At least one metric row is required.")

    keys = set(rows[0])
    if any(set(row) != keys for row in rows):
        raise ValueError("All metric rows must contain the same metric keys.")

    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in sorted(keys)
    }
