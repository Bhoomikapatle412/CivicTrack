"""Hybrid dense + BM25 retrieval with RRF fusion and optional reranking."""

from __future__ import annotations

from typing import Any

from src.civictrack.retrieval.bm25 import BM25Retriever
from src.civictrack.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Combine Qdrant vector results and BM25 results for a text query."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedding_service: Any,
        vector_store: Any,
        *,
        bm25_retriever: BM25Retriever | None = None,
        rrf_rank_constant: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.bm25 = bm25_retriever or BM25Retriever(chunks)
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.rrf_rank_constant = rrf_rank_constant
        self.weights = {
            "vector": vector_weight,
            "bm25": bm25_weight,
        }

        if rrf_rank_constant <= 0:
            raise ValueError("rrf_rank_constant must be positive.")
        if vector_weight < 0 or bm25_weight < 0:
            raise ValueError("Retrieval weights must be non-negative.")
        if vector_weight == 0 and bm25_weight == 0:
            raise ValueError("At least one retrieval weight must be positive.")

    def retrieve_candidates(
        self,
        query: str,
        *,
        candidate_limit: int = 20,
        document_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return vector, lexical, and fused candidate rankings."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if (
            not isinstance(candidate_limit, int)
            or isinstance(candidate_limit, bool)
            or candidate_limit <= 0
        ):
            raise ValueError("candidate_limit must be a positive integer.")

        query_vectors = self.embedding_service.embed_queries([query])
        if len(query_vectors) != 1:
            raise RuntimeError("Embedding service returned an unexpected query count.")

        vector_results = self.vector_store.search(
            query_vectors[0],
            limit=candidate_limit,
            document_id=document_id,
            language=language,
        )
        bm25_results = self.bm25.search(
            query,
            limit=candidate_limit,
            document_id=document_id,
            language=language,
        )
        hybrid_results = reciprocal_rank_fusion(
            {
                "vector": vector_results,
                "bm25": bm25_results,
            },
            weights=self.weights,
            rank_constant=self.rrf_rank_constant,
        )

        return {
            "vector": vector_results,
            "bm25": bm25_results,
            "hybrid": hybrid_results,
        }

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_limit: int = 20,
        document_id: str | None = None,
        language: str | None = None,
        reranker: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Return fused candidates, optionally reordered by a cross-encoder."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        rankings = self.retrieve_candidates(
            query,
            candidate_limit=candidate_limit,
            document_id=document_id,
            language=language,
        )
        results = rankings["hybrid"]

        if reranker is not None and results:
            results = reranker.rerank(query, results, limit=limit)

        return results[:limit]
