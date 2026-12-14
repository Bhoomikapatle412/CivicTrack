"""End-to-end retrieval and grounded answer service for CivicTrack."""

from __future__ import annotations

from typing import Any

from src.civictrack.generation.answer import GroundedAnswerGenerator
from src.civictrack.ingestion.language_detector import detect_language
from src.civictrack.retrieval.hybrid import HybridRetriever


class CivicTrackQAService:
    """
    Coordinate hybrid retrieval and grounded answer generation.

    This class is a framework-independent application service. It does not
    create an HTTP server or access government complaint systems.
    """

    DEFAULT_TOP_K = 5
    DEFAULT_CANDIDATE_LIMIT = 20

    def __init__(
        self,
        retriever: HybridRetriever,
        answer_generator: GroundedAnswerGenerator,
        *,
        reranker: Any | None = None,
        top_k: int = DEFAULT_TOP_K,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    ) -> None:
        if retriever is None or not callable(
            getattr(retriever, "search", None)
        ):
            raise TypeError("retriever must provide a search method.")

        if answer_generator is None or not callable(
            getattr(answer_generator, "generate", None)
        ):
            raise TypeError("answer_generator must provide a generate method.")

        self._validate_positive_integer("top_k", top_k)
        self._validate_positive_integer("candidate_limit", candidate_limit)

        self.retriever = retriever
        self.answer_generator = answer_generator
        self.reranker = reranker
        self.top_k = top_k
        self.candidate_limit = candidate_limit

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")

    @staticmethod
    def _resolve_response_language(
        question: str,
        requested_language: str | None,
    ) -> str:
        """Resolve the answer language from an explicit preference or query."""
        if requested_language is not None:
            if requested_language not in {"en", "hi"}:
                raise ValueError("response_language must be 'en' or 'hi'.")
            return requested_language

        detected = detect_language(question).get("language")
        return "hi" if detected == "hi" else "en"

    def ask(
        self,
        question: str,
        *,
        response_language: str | None = None,
        document_id: str | None = None,
        retrieval_language: str | None = None,
        top_k: int | None = None,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve evidence and return a grounded answer with source citations.

        response_language controls the output language. retrieval_language,
        when supplied, filters source chunks by their indexed language.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        cleaned_question = question.strip()
        resolved_language = self._resolve_response_language(
            cleaned_question,
            response_language,
        )

        active_top_k = self.top_k if top_k is None else top_k
        active_candidate_limit = (
            self.candidate_limit
            if candidate_limit is None
            else candidate_limit
        )
        self._validate_positive_integer("top_k", active_top_k)
        self._validate_positive_integer(
            "candidate_limit",
            active_candidate_limit,
        )

        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string when supplied.")

        if retrieval_language is not None and retrieval_language not in {
            "en",
            "hi",
            "mixed",
            "unknown",
        }:
            raise ValueError(
                "retrieval_language must be en, hi, mixed, or unknown."
            )

        candidates = self.retriever.search(
            cleaned_question,
            limit=active_top_k,
            candidate_limit=active_candidate_limit,
            document_id=document_id,
            language=retrieval_language,
            reranker=self.reranker,
        )

        if not isinstance(candidates, list):
            raise TypeError("The retriever must return a list of candidates.")

        answer = self.answer_generator.generate(
            cleaned_question,
            candidates,
            response_language=resolved_language,
        )

        return {
            "query": cleaned_question,
            "response_language": resolved_language,
            "retrieved_count": len(candidates),
            **answer,
        }
