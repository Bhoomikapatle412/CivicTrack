"""BM25 keyword retrieval over CivicTrack's persisted document chunks."""

from __future__ import annotations

import unicodedata
from typing import Any

from rank_bm25 import BM25Okapi


class BM25Retriever:
    """Build an in-memory BM25 index and return citation-aware chunk results."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        document_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list.")
        if document_metadata is not None and not isinstance(document_metadata, dict):
            raise TypeError("document_metadata must be a dictionary.")

        self.document_metadata = dict(document_metadata or {})
        self.chunks: list[dict[str, Any]] = []
        self.tokenized_corpus: list[list[str]] = []
        seen_ids: set[str] = set()

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError(f"Chunk {index} must be a dictionary.")
            chunk_id = chunk.get("chunk_id")
            text = chunk.get("text")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Chunk {index} must have a non-empty chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id found: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {index} must have non-empty text.")

            tokens = self.tokenize(text)
            if not tokens:
                raise ValueError(f"Chunk {index} contains no searchable tokens.")

            self.chunks.append(dict(chunk))
            self.tokenized_corpus.append(tokens)
            seen_ids.add(chunk_id)

        self.index = (
            BM25Okapi(self.tokenized_corpus)
            if self.tokenized_corpus
            else None
        )

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """
        Split Unicode words while retaining combining marks.

        Devanagari vowel signs and other combining marks are attached to the
        preceding letter, preventing Hindi words from being split into pieces.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        tokens: list[str] = []
        current: list[str] = []

        for character in text.casefold():
            category = unicodedata.category(character)
            if category.startswith(("L", "N")):
                current.append(character)
            elif category.startswith("M") and current:
                current.append(character)
            else:
                if current:
                    tokens.append("".join(current))
                    current = []

        if current:
            tokens.append("".join(current))

        return tokens

    def search(
        self,
        query: str,
        limit: int = 10,
        document_id: str | None = None,
        language: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        query_tokens = self.tokenize(query)
        if not query_tokens or self.index is None:
            return []

        query_terms = set(query_tokens)
        scores = self.index.get_scores(query_tokens)
        results: list[dict[str, Any]] = []

        for chunk, tokens, score in zip(self.chunks, self.tokenized_corpus, scores):
            if document_id is not None and chunk.get("document_id") != document_id:
                continue
            if language is not None and chunk.get("language") != language:
                continue
            if not query_terms.intersection(tokens):
                continue

            item = dict(chunk)
            source_hash = self.document_metadata.get("source_sha256")
            if source_hash is not None:
                item["source_sha256"] = source_hash

            title = (
                self.document_metadata.get("title")
                or self.document_metadata.get("file_name")
            )
            if title is not None:
                item["document_title"] = title

            file_name = (
                self.document_metadata.get("source_file_name")
                or self.document_metadata.get("file_name")
            )
            if file_name is not None:
                item["source_file_name"] = file_name

            for key in ("source_url", "source_authority", "version"):
                if self.document_metadata.get(key) is not None:
                    item[key] = self.document_metadata[key]

            item["point_id"] = str(chunk["chunk_id"])
            item["score"] = float(score)
            item["bm25_score"] = float(score)
            item["retrieval_source"] = "bm25"
            results.append(item)

        results.sort(
            key=lambda item: (
                -item["bm25_score"],
                item.get("chunk_index", 0),
                item["chunk_id"],
            )
        )
        return results[:limit]
