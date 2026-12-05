
"""
CivicTrack Document Ingestion Pipeline

Coordinates the complete document ingestion workflow:

1. PDF text extraction
2. Page-level text normalization
3. Structure-aware document chunking

Preserves document metadata, original page numbers,
language information and extraction statistics.
"""

from pathlib import Path
from typing import Any

from src.civictrack.ingestion.pdf_extractor import extract_pdf
from src.civictrack.ingestion.text_normalizer import normalize_text
from src.civictrack.ingestion.chunker import DocumentChunker


class DocumentIngestionError(Exception):
    """Raised when the document ingestion pipeline fails."""


def ingest_pdf(
    pdf_path: str | Path,
    document_id: str,
    chunker: DocumentChunker | None = None,
) -> dict[str, Any]:
    """
    Run the complete ingestion pipeline for a PDF document.

    Args:
        pdf_path: Path to the source PDF.
        document_id: Unique identifier assigned to the document.
        chunker: Optional configured DocumentChunker instance.
                 If omitted, the default CivicTrack configuration
                 is used.

    Returns:
        Dictionary containing:
            - document: Extracted document metadata.
            - extraction_statistics: PDF extraction statistics.
            - normalization_statistics: Normalization statistics.
            - chunk_statistics: Chunking statistics.
            - pages: Page-level extracted and normalized content.
            - chunks: Final document chunks.

    Raises:
        ValueError: If document_id is invalid.
        DocumentIngestionError: If a pipeline stage fails.
    """

    if not isinstance(document_id, str):
        raise TypeError("document_id must be a string.")

    document_id = document_id.strip()

    if not document_id:
        raise ValueError("document_id cannot be empty.")

    path = Path(pdf_path)

    try:
        # -------------------------------------------------
        # STEP 1: PDF EXTRACTION
        # -------------------------------------------------

        extraction_result = extract_pdf(path)

        extracted_pages = extraction_result["pages"]

        # -------------------------------------------------
        # STEP 2: PAGE-LEVEL TEXT NORMALIZATION
        # -------------------------------------------------

        normalized_pages = []
        normalized_pages_count = 0
        empty_normalized_pages = 0
        normalized_characters = 0

        for page in extracted_pages:

            original_text = page["text"]
            normalized_text = normalize_text(original_text)

            if normalized_text:
                normalized_pages_count += 1
            else:
                empty_normalized_pages += 1

            normalized_characters += len(normalized_text)

            # Preserve original extraction information.
            # Add normalized_text for the chunking stage.
            normalized_page = {
                **page,
                "normalized_text": normalized_text,
            }

            normalized_pages.append(normalized_page)

        # -------------------------------------------------
        # STEP 3: DOCUMENT CHUNKING
        # -------------------------------------------------

        active_chunker = chunker or DocumentChunker()

        chunks = active_chunker.chunk_document(
            normalized_pages,
            document_id,
        )

        # -------------------------------------------------
        # STEP 4: INGESTION STATISTICS
        # -------------------------------------------------

        total_chunk_tokens = sum(
            chunk["token_count"]
            for chunk in chunks
        )

        chunk_languages = {}

        for chunk in chunks:
            language = chunk["language"]

            chunk_languages[language] = (
                chunk_languages.get(language, 0) + 1
            )

        return {
            "document": {
                **extraction_result["document"],
                "document_id": document_id,
            },

            "extraction_statistics": (
                extraction_result["statistics"]
            ),

            "normalization_statistics": {
                "total_pages": len(normalized_pages),
                "pages_with_normalized_text": (
                    normalized_pages_count
                ),
                "empty_normalized_pages": (
                    empty_normalized_pages
                ),
                "total_normalized_characters": (
                    normalized_characters
                ),
            },

            "chunk_statistics": {
                "total_chunks": len(chunks),
                "total_chunk_tokens": total_chunk_tokens,
                "average_chunk_tokens": (
                    round(total_chunk_tokens / len(chunks), 2)
                    if chunks
                    else 0
                ),
                "language_distribution": chunk_languages,
            },

            "pages": normalized_pages,
            "chunks": chunks,
        }

    except (FileNotFoundError, ValueError, TypeError):
        raise

    except Exception as exc:
        raise DocumentIngestionError(
            f"Document ingestion failed: {exc}"
        ) from exc
