"""
Persistent storage for processed CivicTrack PDF documents.

Artifacts are stored as JSON under data/processed/<document_id>/<sha256>.json.
The original source PDF is never copied or modified by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5


class DocumentStorageError(Exception):
    """Raised when a processed document cannot be stored or loaded."""


class DocumentStorage:
    """Persist ingestion results as reproducible, atomic JSON artifacts."""

    DEFAULT_ROOT = Path("data/processed")
    CHUNK_NAMESPACE = UUID("bcf2f55a-92d7-4f59-9e46-4db2c59a43ca")

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else self.DEFAULT_ROOT

    @staticmethod
    def calculate_file_hash(file_path: str | Path) -> str:
        """Return the SHA-256 digest of a source file, streamed in blocks."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Source file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Source path is not a file: {path}")

        digest = hashlib.sha256()
        try:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            raise DocumentStorageError(
                f"Unable to hash source file: {path}"
            ) from exc
        return digest.hexdigest()

    @staticmethod
    def _validate_document_id(document_id: str) -> str:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string.")
        document_id = document_id.strip()
        if not document_id:
            raise ValueError("document_id cannot be empty.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", document_id):
            raise ValueError(
                "document_id may contain only letters, numbers, dots, "
                "underscores and hyphens, and must be at most 128 characters."
            )
        if document_id in {".", ".."}:
            raise ValueError("document_id is not a valid directory name.")
        return document_id

    @classmethod
    def _stable_chunk_id(
        cls,
        source_hash: str,
        document_id: str,
        chunk_index: int,
        chunk_text: str,
    ) -> str:
        identity = "\0".join(
            (source_hash, document_id, str(chunk_index), chunk_text)
        )
        return str(uuid5(cls.CHUNK_NAMESPACE, identity))

    @staticmethod
    def _atomic_write(destination: Path, payload: str) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)

            os.replace(temporary_path, destination)
            temporary_path = None
        except OSError as exc:
            raise DocumentStorageError(
                f"Unable to write processed document: {destination}"
            ) from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def save(
        self,
        ingestion_result: dict[str, Any],
        source_path: str | Path,
    ) -> dict[str, Any]:
        """
        Save one completed ingestion result and return artifact metadata.

        Duplicate ingestion of the same source and document ID resolves to
        the same path and safely replaces the artifact atomically.
        """
        if not isinstance(ingestion_result, dict):
            raise TypeError("ingestion_result must be a dictionary.")

        document = ingestion_result.get("document")
        chunks = ingestion_result.get("chunks")
        pages = ingestion_result.get("pages")
        if not isinstance(document, dict):
            raise ValueError("ingestion_result must contain document metadata.")
        if not isinstance(chunks, list) or not isinstance(pages, list):
            raise ValueError("ingestion_result must contain pages and chunks.")

        document_id = self._validate_document_id(document.get("document_id"))
        source = Path(source_path)
        source_hash = self.calculate_file_hash(source)

        persisted_chunks: list[dict[str, Any]] = []
        for expected_index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError("Each chunk must be a dictionary.")
            if chunk.get("document_id") != document_id:
                raise ValueError("Chunk document_id does not match the document.")
            if chunk.get("chunk_index") != expected_index:
                raise ValueError(
                    "Chunks must be ordered with contiguous zero-based indexes."
                )
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each chunk must contain non-empty text.")

            persisted = dict(chunk)
            persisted["chunk_id"] = self._stable_chunk_id(
                source_hash, document_id, expected_index, text
            )
            persisted_chunks.append(persisted)

        artifact = {
            "schema_version": 1,
            "document": {
                **document,
                "document_id": document_id,
                "source_sha256": source_hash,
                "source_file_name": source.name,
                "source_file_size_bytes": source.stat().st_size,
            },
            "extraction_statistics": ingestion_result.get(
                "extraction_statistics", {}
            ),
            "normalization_statistics": ingestion_result.get(
                "normalization_statistics", {}
            ),
            "chunk_statistics": {
                **ingestion_result.get("chunk_statistics", {}),
                "total_chunks": len(persisted_chunks),
            },
            "pages": pages,
            "chunks": persisted_chunks,
        }

        try:
            serialized = json.dumps(
                artifact,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Ingestion result contains data that cannot be serialized to JSON."
            ) from exc

        destination = self.root / document_id / f"{source_hash}.json"
        self._atomic_write(destination, serialized)

        return {
            "document_id": document_id,
            "source_sha256": source_hash,
            "artifact_path": str(destination),
            "chunk_count": len(persisted_chunks),
            "page_count": len(pages),
            "chunk_ids": [
                chunk["chunk_id"] for chunk in persisted_chunks
            ],
        }

    def load(
        self,
        document_id: str,
        source_hash: str,
    ) -> dict[str, Any]:
        """Load an artifact by document ID and source SHA-256."""
        document_id = self._validate_document_id(document_id)
        if not isinstance(source_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", source_hash
        ):
            raise ValueError("source_hash must be a lowercase SHA-256 digest.")

        path = self.root / document_id / f"{source_hash}.json"
        if not path.exists():
            raise FileNotFoundError(f"Processed artifact not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as artifact_file:
                artifact = json.load(artifact_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise DocumentStorageError(
                f"Unable to load processed artifact: {path}"
            ) from exc

        if (
            not isinstance(artifact, dict)
            or artifact.get("document", {}).get("source_sha256") != source_hash
            or artifact.get("document", {}).get("document_id") != document_id
        ):
            raise DocumentStorageError(
                "Processed artifact metadata does not match its requested identity."
            )
        return artifact
