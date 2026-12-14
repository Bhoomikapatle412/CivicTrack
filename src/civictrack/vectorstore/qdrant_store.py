"""
Persistent local Qdrant vector store for CivicTrack document chunks.

This adapter stores vectors and citation-oriented payload metadata. It does
not run a Qdrant server and can later be switched to server mode separately.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence
from uuid import UUID

from qdrant_client import QdrantClient, models


class VectorStoreError(Exception):
    """Raised when vectors or stored document metadata are invalid."""


class QdrantVectorStore:
    """Index and search document chunks in Qdrant local persistent mode."""

    DEFAULT_PATH = Path("data/vector_db")
    DEFAULT_COLLECTION = "civictrack_documents"
    DEFAULT_VECTOR_SIZE = 384

    def __init__(
        self,
        path: str | Path | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        vector_size: int = DEFAULT_VECTOR_SIZE,
        client: QdrantClient | None = None,
    ) -> None:
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string.")
        if not isinstance(vector_size, int) or isinstance(vector_size, bool) or vector_size <= 0:
            raise ValueError("vector_size must be a positive integer.")

        self.collection_name = collection_name.strip()
        self.vector_size = vector_size
        self.path = Path(path) if path is not None else self.DEFAULT_PATH
        self.client = client or QdrantClient(path=str(self.path))

    def close(self) -> None:
        """Close the local database handle."""
        self.client.close()

    def ensure_collection(self) -> None:
        """Create the collection if missing; reject incompatible collections."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise VectorStoreError(
                "The existing collection uses named vectors; "
                "CivicTrack expects one unnamed dense vector."
            )
        if vectors.size != self.vector_size:
            raise VectorStoreError(
                f"Collection vector size is {vectors.size}; "
                f"configured size is {self.vector_size}."
            )
        if vectors.distance != models.Distance.COSINE:
            raise VectorStoreError(
                "The existing collection must use cosine distance."
            )

    @staticmethod
    def _as_vector(vector: Sequence[float], expected_size: int) -> list[float]:
        if isinstance(vector, (str, bytes)):
            raise VectorStoreError("An embedding must be a numeric sequence.")
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise VectorStoreError("An embedding contains invalid values.") from exc

        if len(values) != expected_size:
            raise VectorStoreError(
                f"Embedding has {len(values)} dimensions; expected {expected_size}."
            )
        if not all(math.isfinite(value) for value in values):
            raise VectorStoreError("Embedding contains a non-finite value.")
        return values

    def index_chunks(
        self,
        chunks: list[dict[str, Any]],
        vectors: Sequence[Sequence[float]],
        document: dict[str, Any],
    ) -> int:
        """Upsert stable chunk IDs and their metadata into the collection."""
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list.")
        if not isinstance(document, dict):
            raise TypeError("document must be a dictionary.")
        if not chunks:
            if len(vectors) != 0:
                raise ValueError("Vectors were supplied without chunks.")
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("The number of chunks and vectors must match.")

        document_id = document.get("document_id")
        source_hash = document.get("source_sha256")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document must contain a non-empty document_id.")
        if (
            not isinstance(source_hash, str)
            or len(source_hash) != 64
            or any(char not in "0123456789abcdef" for char in source_hash)
        ):
            raise ValueError("document must contain a lowercase SHA-256 source_sha256.")

        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if not isinstance(chunk, dict):
                raise TypeError(f"Chunk {index} must be a dictionary.")
            if chunk.get("document_id") != document_id:
                raise ValueError(f"Chunk {index} belongs to a different document.")
            if chunk.get("chunk_index") != index:
                raise ValueError("Chunks must have contiguous zero-based indexes.")

            chunk_id = chunk.get("chunk_id")
            try:
                point_id = str(UUID(str(chunk_id)))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(
                    f"Chunk {index} must have a UUID chunk_id."
                ) from exc

            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {index} must contain non-empty text.")

            payload = {
                "document_id": document_id,
                "chunk_id": point_id,
                "chunk_index": index,
                "text": text,
                "section": chunk.get("section", "General"),
                "page_numbers": chunk.get("page_numbers", []),
                "language": chunk.get("language", "unknown"),
                "source_sha256": source_hash,
            }
            if chunk.get("token_count") is not None:
                payload["token_count"] = chunk["token_count"]

            document_title = document.get("title") or document.get("file_name")
            source_file_name = document.get("source_file_name") or document.get("file_name")
            if document_title is not None:
                payload["document_title"] = document_title
            if source_file_name is not None:
                payload["source_file_name"] = source_file_name

            for optional_key in ("source_url", "source_authority", "version"):
                if document.get(optional_key) is not None:
                    payload[optional_key] = document[optional_key]

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=self._as_vector(vector, self.vector_size),
                    payload=payload,
                )
            )

        self.ensure_collection()
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Qdrant failed to index document chunks.") from exc

        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        document_id: str | None = None,
        language: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search by vector, optionally filtering by document or language."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        vector = self._as_vector(query_vector, self.vector_size)

        if not self.client.collection_exists(self.collection_name):
            return []

        conditions = []
        if document_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            )
        if language is not None:
            conditions.append(
                models.FieldCondition(
                    key="language",
                    match=models.MatchValue(value=language),
                )
            )

        query_filter = models.Filter(must=conditions) if conditions else None
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError("Qdrant vector search failed.") from exc

        results = []
        for point in response.points:
            results.append({
                "point_id": str(point.id),
                "score": float(point.score),
                **(point.payload or {}),
            })
        return results
