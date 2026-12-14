"""Multilingual cross-encoder reranking for CivicTrack retrieval candidates."""

from __future__ import annotations

import math
from typing import Any


class RerankingError(Exception):
    """Raised when candidate passages cannot be reranked."""


class CrossEncoderReranker:
    """Rerank a small candidate set with a multilingual Sentence Transformers model."""

    DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    DEFAULT_MAX_LENGTH = 512

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = DEFAULT_MAX_LENGTH,
        model: Any | None = None,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        self.model_name = model_name.strip()
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        if model is None:
            try:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(
                    self.model_name,
                    device=device,
                    max_length=max_length,
                )
            except Exception as exc:
                raise RerankingError(
                    f"Unable to load reranker '{self.model_name}'."
                ) from exc

        self.model = model
        self.tokenizer = getattr(model, "tokenizer", None)
        if self.tokenizer is None:
            raise ValueError("The reranker must expose its tokenizer.")

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(candidates, list):
            raise TypeError("candidates must be a list.")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if not candidates:
            return []

        pairs: list[tuple[str, str]] = []
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise TypeError(f"Candidate {index} must be a dictionary.")
            text = candidate.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Candidate {index} must contain non-empty text.")

            try:
                encoded = self.tokenizer(
                    query,
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )
                input_ids = encoded["input_ids"]
                if input_ids and isinstance(input_ids[0], list):
                    input_ids = input_ids[0]
                token_count = len(input_ids)
            except Exception as exc:
                raise RerankingError(
                    f"Unable to validate reranker input {index}."
                ) from exc

            if token_count > self.max_length:
                raise RerankingError(
                    f"Candidate {index} exceeds the reranker input limit "
                    f"({token_count} > {self.max_length} tokens)."
                )
            pairs.append((query, text))

        try:
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            if scores and isinstance(scores[0], list):
                scores = [value[0] for value in scores]
        except Exception as exc:
            raise RerankingError("The cross-encoder failed to score candidates.") from exc

        if not isinstance(scores, (list, tuple)) or len(scores) != len(candidates):
            raise RerankingError("The cross-encoder returned an unexpected score count.")

        reranked = []
        for candidate, score in zip(candidates, scores):
            numeric_score = float(score)
            if not math.isfinite(numeric_score):
                raise RerankingError("The cross-encoder returned a non-finite score.")
            item = dict(candidate)
            item["reranker_score"] = numeric_score
            reranked.append(item)

        reranked.sort(
            key=lambda item: (
                -item["reranker_score"],
                -item.get("rrf_score", 0.0),
                item.get("chunk_id", ""),
            )
        )
        return reranked[:limit]
