"""Local runtime composition for the CivicTrack question-answer service."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import models

from src.civictrack.embeddings.service import EmbeddingService
from src.civictrack.generation.answer import GroundedAnswerGenerator
from src.civictrack.generation.gemini import GeminiProvider
from src.civictrack.generation.service import CivicTrackQAService
from src.civictrack.ingestion.storage import (
    DocumentStorage,
    DocumentStorageError,
)
from src.civictrack.retrieval.bm25 import BM25Retriever
from src.civictrack.retrieval.hybrid import HybridRetriever
from src.civictrack.vectorstore.qdrant_store import QdrantVectorStore


class RuntimeConfigurationError(RuntimeError):
    """Raised when local documents, vector index, or settings are not ready."""


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime paths and model settings loaded from environment variables."""

    document_id: str = "nidaan-citizen-manual-en"
    processed_root: Path = Path("data/processed")
    qdrant_path: Path = Path("data/vector_db")
    collection_name: str = QdrantVectorStore.DEFAULT_COLLECTION
    embedding_model: str = EmbeddingService.DEFAULT_MODEL
    gemini_model: str = GeminiProvider.DEFAULT_MODEL
    top_k: int = CivicTrackQAService.DEFAULT_TOP_K
    candidate_limit: int = CivicTrackQAService.DEFAULT_CANDIDATE_LIMIT

    @classmethod
    def from_environment(cls) -> "RuntimeConfig":
        """Read configuration without loading any models or opening databases."""
        document_id = os.getenv(
            "CIVICTRACK_DOCUMENT_ID",
            "nidaan-citizen-manual-en",
        ).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", document_id):
            raise RuntimeConfigurationError(
                "CIVICTRACK_DOCUMENT_ID contains invalid characters."
            )

        processed_root_value = os.getenv(
            "CIVICTRACK_PROCESSED_ROOT",
            "data/processed",
        ).strip()
        qdrant_path_value = os.getenv(
            "CIVICTRACK_QDRANT_PATH",
            "data/vector_db",
        ).strip()
        collection_name = os.getenv(
            "CIVICTRACK_QDRANT_COLLECTION",
            QdrantVectorStore.DEFAULT_COLLECTION,
        ).strip()
        embedding_model = os.getenv(
            "CIVICTRACK_EMBEDDING_MODEL",
            EmbeddingService.DEFAULT_MODEL,
        ).strip()
        gemini_model = os.getenv(
            "CIVICTRACK_GEMINI_MODEL",
            GeminiProvider.DEFAULT_MODEL,
        ).strip()

        if not processed_root_value:
            raise RuntimeConfigurationError(
                "CIVICTRACK_PROCESSED_ROOT cannot be empty."
            )
        if not qdrant_path_value:
            raise RuntimeConfigurationError(
                "CIVICTRACK_QDRANT_PATH cannot be empty."
            )
        if not collection_name:
            raise RuntimeConfigurationError(
                "CIVICTRACK_QDRANT_COLLECTION cannot be empty."
            )
        if not embedding_model:
            raise RuntimeConfigurationError(
                "CIVICTRACK_EMBEDDING_MODEL cannot be empty."
            )
        if not gemini_model:
            raise RuntimeConfigurationError(
                "CIVICTRACK_GEMINI_MODEL cannot be empty."
            )

        return cls(
            document_id=document_id,
            processed_root=Path(processed_root_value),
            qdrant_path=Path(qdrant_path_value),
            collection_name=collection_name,
            embedding_model=embedding_model,
            gemini_model=gemini_model,
        )


@dataclass
class RuntimeResources:
    """Own the clients created while composing the live QA service."""

    qa_service: CivicTrackQAService
    vector_store: QdrantVectorStore
    gemini_provider: GeminiProvider
    closed: bool = False

    def close(self) -> None:
        """Release persistent database and provider resources exactly once."""
        if self.closed:
            return

        self.closed = True
        try:
            self.vector_store.close()
        finally:
            self.gemini_provider.close()


def load_processed_artifact(config: RuntimeConfig) -> dict[str, Any]:
    """
    Load the single selected processed artifact for the configured document.

    Multiple versions are rejected rather than silently choosing an older or
    newer source version. Select and keep one artifact version in the
    configured processed-document directory before starting the API.
    """
    artifact_directory = config.processed_root / config.document_id
    artifacts = sorted(artifact_directory.glob("*.json"))

    if not artifacts:
        raise RuntimeConfigurationError(
            f"No processed artifact found for '{config.document_id}' in "
            f"'{artifact_directory}'. Run the NIDAAN ingestion pipeline first."
        )

    if len(artifacts) > 1:
        raise RuntimeConfigurationError(
            f"Multiple processed versions exist for '{config.document_id}'. "
            "Keep one selected JSON artifact in the directory or configure "
            "an explicit version-selection workflow."
        )

    artifact_path = artifacts[0]
    source_hash = artifact_path.stem
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise RuntimeConfigurationError(
            "The processed artifact filename must be a lowercase SHA-256 digest."
        )

    try:
        artifact = DocumentStorage(config.processed_root).load(
            config.document_id,
            source_hash,
        )
    except (OSError, ValueError, TypeError, AttributeError, DocumentStorageError) as exc:
        raise RuntimeConfigurationError(
            "The processed NIDAAN artifact could not be validated."
        ) from exc

    document = artifact.get("document")
    chunks = artifact.get("chunks")

    if not isinstance(document, dict):
        raise RuntimeConfigurationError(
            "The processed artifact is missing document metadata."
        )
    if not isinstance(chunks, list) or not chunks:
        raise RuntimeConfigurationError(
            "The processed artifact contains no usable chunks."
        )
    if document.get("document_id") != config.document_id:
        raise RuntimeConfigurationError(
            "The processed artifact document ID does not match configuration."
        )
    if document.get("source_sha256") != source_hash:
        raise RuntimeConfigurationError(
            "The processed artifact content hash does not match its filename."
        )

    return artifact


def _verify_vector_index(
    vector_store: QdrantVectorStore,
    document: dict[str, Any],
) -> None:
    """Require indexed vectors for the exact document version being loaded."""
    if not vector_store.client.collection_exists(
        vector_store.collection_name
    ):
        raise RuntimeConfigurationError(
            f"Qdrant collection '{vector_store.collection_name}' does not exist. "
            "Run 'python -m tests.run_nidaan_vector_index' first."
        )

    document_id = document.get("document_id")
    source_hash = document.get("source_sha256")
    if not isinstance(document_id, str) or not isinstance(source_hash, str):
        raise RuntimeConfigurationError(
            "Processed document metadata is missing its ID or source hash."
        )

    count_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
            models.FieldCondition(
                key="source_sha256",
                match=models.MatchValue(value=source_hash),
            ),
        ]
    )

    try:
        count_result = vector_store.client.count(
            collection_name=vector_store.collection_name,
            count_filter=count_filter,
            exact=True,
        )
    except Exception as exc:
        raise RuntimeConfigurationError(
            "Unable to verify the selected document version in Qdrant."
        ) from exc

    if getattr(count_result, "count", 0) <= 0:
        raise RuntimeConfigurationError(
            "The selected processed document version has no matching vectors "
            "in Qdrant. Run 'python -m tests.run_nidaan_vector_index' to index it."
        )


def build_runtime(
    config: RuntimeConfig | None = None,
) -> RuntimeResources:
    """
    Build the real local QA stack from the processed artifact and Qdrant index.

    The multilingual reranker is intentionally not loaded by default: the
    current pilot evaluation showed no benefit over the hybrid RRF ranking.
    """
    active_config = config or RuntimeConfig.from_environment()
    artifact = load_processed_artifact(active_config)
    document = artifact["document"]
    chunks = artifact["chunks"]

    vector_store: QdrantVectorStore | None = None
    gemini_provider: GeminiProvider | None = None

    try:
        vector_store = QdrantVectorStore(
            path=active_config.qdrant_path,
            collection_name=active_config.collection_name,
        )
        _verify_vector_index(vector_store, document)

        embedding_service = EmbeddingService(
            model_name=active_config.embedding_model,
        )
        bm25_retriever = BM25Retriever(
            chunks,
            document_metadata=document,
        )
        hybrid_retriever = HybridRetriever(
            chunks=chunks,
            embedding_service=embedding_service,
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
        )

        gemini_provider = GeminiProvider(
            model_name=active_config.gemini_model,
        )
        answer_generator = GroundedAnswerGenerator(gemini_provider)
        qa_service = CivicTrackQAService(
            retriever=hybrid_retriever,
            answer_generator=answer_generator,
            top_k=active_config.top_k,
            candidate_limit=active_config.candidate_limit,
        )

        return RuntimeResources(
            qa_service=qa_service,
            vector_store=vector_store,
            gemini_provider=gemini_provider,
        )
    except Exception:
        if vector_store is not None:
            vector_store.close()
        if gemini_provider is not None:
            gemini_provider.close()
        raise
