"""Reciprocal Rank Fusion for combining independent retrieval rankings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[dict[str, Any]]],
    *,
    weights: Mapping[str, float] | None = None,
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    """
    Fuse ranked result lists without comparing incompatible raw scores.

    Result identity uses chunk_id (preferred) or point_id. Each source can
    contribute at most once per chunk. A deterministic tie-break is applied.
    """
    if not isinstance(rankings, Mapping):
        raise TypeError("rankings must be a mapping of source names to result lists.")
    if not isinstance(rank_constant, int) or isinstance(rank_constant, bool) or rank_constant <= 0:
        raise ValueError("rank_constant must be a positive integer.")

    active_weights = dict(weights or {})
    for source, weight in active_weights.items():
        if not isinstance(weight, (int, float)) or weight < 0:
            raise ValueError(f"Weight for source '{source}' must be non-negative.")

    fused: dict[str, dict[str, Any]] = {}

    for source, results in rankings.items():
        if not isinstance(source, str) or not source:
            raise ValueError("Every ranking source must have a non-empty name.")
        if not isinstance(results, Sequence):
            raise TypeError(f"Ranking '{source}' must be a sequence.")

        weight = float(active_weights.get(source, 1.0))
        seen_in_source: set[str] = set()

        for rank, result in enumerate(results, start=1):
            if not isinstance(result, dict):
                raise TypeError(f"Ranking '{source}' contains a non-dictionary result.")
            identity = result.get("chunk_id") or result.get("point_id")
            if not isinstance(identity, str) or not identity:
                raise ValueError(
                    f"Ranking '{source}' result {rank} has no chunk_id or point_id."
                )
            if identity in seen_in_source:
                continue
            seen_in_source.add(identity)

            entry = fused.setdefault(identity, {
                **result,
                "chunk_id": identity,
                "rrf_score": 0.0,
                "retrieval_sources": [],
                "source_ranks": {},
            })
            entry["rrf_score"] += weight / (rank_constant + rank)
            entry["retrieval_sources"].append(source)
            entry["source_ranks"][source] = rank

            # Fill missing metadata from another source's copy of the same chunk.
            for key, value in result.items():
                if key not in entry or entry[key] is None:
                    entry[key] = value

    return sorted(
        fused.values(),
        key=lambda item: (-item["rrf_score"], item["chunk_id"]),
    )
