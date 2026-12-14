"""
Embedding service for CivicTrack's multilingual retrieval pipeline.

The default model is intfloat/multilingual-e5-small. E5 retrieval inputs
must use "passage: " for indexed content and "query: " for user queries.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


class EmbeddingError(Exception):
    """Raised when text cannot be embedded safely."""


class EmbeddingService:
    """Generate normalized E5 embeddings for passages and search queries."""

    DEFAULT_MODEL = "intfloat/multilingual-e5-small"
    DEFAULT_DIMENSION = 384
    DEFAULT_MAX_SEQUENCE_LENGTH = 512

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = 16,
        embedding_dimension: int = DEFAULT_DIMENSION,
        model: Any | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if (
            not isinstance(embedding_dimension, int)
            or isinstance(embedding_dimension, bool)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension must be a positive integer.")

        self.model_name = model_name.strip()
        self.device = device
        self.batch_size = batch_size
        self.embedding_dimension = embedding_dimension

        if model is None:
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device=device)
            except Exception as exc:
                raise EmbeddingError(
                    f"Unable to load embedding model '{self.model_name}'. "
                    "Check the installed dependencies and model download access."
                ) from exc

        self.model = model
        self.max_sequence_length = int(
            getattr(model, "max_seq_length", self.DEFAULT_MAX_SEQUENCE_LENGTH)
        )
        self.tokenizer = getattr(model, "tokenizer", None)
        if self.max_sequence_length <= 0:
            raise ValueError("The model's maximum sequence length is invalid.")
        if self.tokenizer is None:
            raise ValueError("The embedding model must expose its tokenizer.")

    def _validate_input_lengths(self, prefixed_texts: list[str]) -> None:
        """Reject oversized text rather than silently accepting model truncation."""
        for index, text in enumerate(prefixed_texts):
            try:
                encoded = self.tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )
                token_ids = encoded["input_ids"]
                if token_ids and isinstance(token_ids[0], list):
                    token_ids = token_ids[0]
                token_count = len(token_ids)
            except Exception as exc:
                raise EmbeddingError(
                    f"Unable to validate token length for input {index}."
                ) from exc

            if token_count > self.max_sequence_length:
                raise EmbeddingError(
                    f"Input {index} contains {token_count} model tokens, "
                    f"exceeding the model limit of {self.max_sequence_length}. "
                    "Reduce the document chunk size before embedding."
                )

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings.")

        if not texts:
            return []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"Text at index {index} must be a string.")
            if not text.strip():
                raise ValueError(f"Text at index {index} cannot be empty.")

        prefixed_texts = [f"{prefix}{text.strip()}" for text in texts]
        self._validate_input_lengths(prefixed_texts)

        try:
            encoded = self.model.encode(
                prefixed_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
        except Exception as exc:
            raise EmbeddingError("The embedding model failed to encode text.") from exc

        if not isinstance(encoded, (list, tuple)) or len(encoded) != len(texts):
            raise EmbeddingError("The embedding model returned an unexpected result.")

        vectors: list[list[float]] = []
        for index, vector in enumerate(encoded):
            try:
                values = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise EmbeddingError(
                    f"Embedding {index} is not a valid numeric vector."
                ) from exc

            if len(values) != self.embedding_dimension:
                raise EmbeddingError(
                    f"Embedding {index} has {len(values)} dimensions; "
                    f"expected {self.embedding_dimension}."
                )
            if not all(math.isfinite(value) for value in values):
                raise EmbeddingError(
                    f"Embedding {index} contains a non-finite value."
                )
            vectors.append(values)

        return vectors

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document chunks with the E5 passage prefix."""
        return self._encode(texts, "passage: ")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode search queries with the E5 query prefix."""
        return self._encode(texts, "query: ")
