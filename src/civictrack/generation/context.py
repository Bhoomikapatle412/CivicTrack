"""Evidence context assembly for grounded CivicTrack responses."""

from __future__ import annotations

from typing import Any


class ContextAssemblyError(ValueError):
    """Raised when retrieved evidence cannot be assembled safely."""


class ContextAssembler:
    """Build a bounded evidence context and response-scoped citation registry."""

    DEFAULT_MAX_PASSAGES = 5
    DEFAULT_MAX_CONTEXT_CHARACTERS = 16_000

    def __init__(
        self,
        max_passages: int = DEFAULT_MAX_PASSAGES,
        max_context_characters: int = DEFAULT_MAX_CONTEXT_CHARACTERS,
    ) -> None:
        if (
            not isinstance(max_passages, int)
            or isinstance(max_passages, bool)
            or max_passages <= 0
        ):
            raise ValueError("max_passages must be a positive integer.")

        if (
            not isinstance(max_context_characters, int)
            or isinstance(max_context_characters, bool)
            or max_context_characters <= 0
        ):
            raise ValueError(
                "max_context_characters must be a positive integer."
            )

        self.max_passages = max_passages
        self.max_context_characters = max_context_characters

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        """Return cleaned optional text metadata."""
        if not isinstance(value, str):
            return None

        cleaned = value.strip()
        return cleaned or None

    @staticmethod
    def _normalize_page_numbers(value: Any) -> list[int]:
        """Keep unique, positive integer page numbers in their original order."""
        if value is None:
            return []

        if not isinstance(value, (list, tuple)):
            return []

        pages: list[int] = []
        seen: set[int] = set()

        for page in value:
            if (
                isinstance(page, int)
                and not isinstance(page, bool)
                and page > 0
                and page not in seen
            ):
                pages.append(page)
                seen.add(page)

        return pages

    @staticmethod
    def _format_passage(passage: dict[str, Any]) -> str:
        """Format one evidence passage with its traceable source metadata."""
        pages = passage["page_numbers"]
        page_label = (
            ", ".join(str(page) for page in pages)
            if pages
            else "not recorded"
        )

        lines = [
            f"[{passage['citation_id']}]",
            f"Source: {passage['document_title']}",
            f"Document ID: {passage['document_id'] or 'not recorded'}",
            f"Pages: {page_label}",
            f"Section: {passage['section']}",
            f"Language: {passage['language']}",
        ]

        if passage["source_authority"]:
            lines.append(f"Authority: {passage['source_authority']}")

        if passage["source_url"]:
            lines.append(f"Source URL: {passage['source_url']}")

        lines.extend(
            [
                "Passage:",
                passage["text"],
            ]
        )

        return "\n".join(lines)

    def assemble(
        self,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Assemble retrieved candidates into bounded evidence context.

        Citation IDs are assigned in retrieval order and are valid only for
        the returned context. Duplicate chunks are included only once.

        Returns:
            {
                "passages": [...],
                "context_text": "...",
                "citations": {
                    "C1": {...source metadata...}
                }
            }
        """
        if not isinstance(candidates, list):
            raise TypeError("candidates must be a list.")

        passages: list[dict[str, Any]] = []
        citation_registry: dict[str, dict[str, Any]] = {}
        context_blocks: list[str] = []
        seen_chunk_ids: set[str] = set()
        context_length = 0

        for index, candidate in enumerate(candidates):
            if len(passages) >= self.max_passages:
                break

            if not isinstance(candidate, dict):
                raise TypeError(
                    f"Candidate {index} must be a dictionary."
                )

            chunk_id = candidate.get("chunk_id") or candidate.get("point_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ContextAssemblyError(
                    f"Candidate {index} has no valid chunk_id or point_id."
                )

            chunk_id = chunk_id.strip()

            if chunk_id in seen_chunk_ids:
                continue

            text = candidate.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ContextAssemblyError(
                    f"Candidate {index} must contain non-empty text."
                )

            document_id = self._optional_text(
                candidate.get("document_id")
            )
            document_title = (
                self._optional_text(candidate.get("document_title"))
                or self._optional_text(candidate.get("source_file_name"))
                or document_id
                or "Unknown source"
            )
            source_file_name = self._optional_text(
                candidate.get("source_file_name")
            )
            source_url = self._optional_text(candidate.get("source_url"))
            source_authority = self._optional_text(
                candidate.get("source_authority")
            )
            source_sha256 = self._optional_text(
                candidate.get("source_sha256")
            )
            version = self._optional_text(candidate.get("version"))

            section = (
                self._optional_text(candidate.get("section"))
                or "General"
            )
            language = (
                self._optional_text(candidate.get("language"))
                or "unknown"
            )
            page_numbers = self._normalize_page_numbers(
                candidate.get("page_numbers")
            )

            citation_id = f"C{len(passages) + 1}"

            passage = {
                "citation_id": citation_id,
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_title": document_title,
                "source_file_name": source_file_name,
                "source_url": source_url,
                "source_authority": source_authority,
                "source_sha256": source_sha256,
                "version": version,
                "page_numbers": page_numbers,
                "section": section,
                "language": language,
                "text": text.strip(),
            }

            block = self._format_passage(passage)
            additional_length = len(block) + (
                2 if context_blocks else 0
            )

            # Never truncate evidence passages. Skip a passage that does not
            # fit so the context cannot contain silently clipped source text.
            if (
                context_length + additional_length
                > self.max_context_characters
            ):
                continue

            passages.append(passage)
            context_blocks.append(block)
            citation_registry[citation_id] = {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_title": document_title,
                "source_file_name": source_file_name,
                "source_url": source_url,
                "source_authority": source_authority,
                "source_sha256": source_sha256,
                "version": version,
                "page_numbers": page_numbers,
                "section": section,
                "language": language,
            }

            seen_chunk_ids.add(chunk_id)
            context_length += additional_length

        return {
            "passages": passages,
            "context_text": "\n\n".join(context_blocks),
            "citations": citation_registry,
        }
