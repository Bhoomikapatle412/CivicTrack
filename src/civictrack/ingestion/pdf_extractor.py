
"""
CivicTrack PDF Extraction Module

Extracts text from PDF documents while preserving:
- Document metadata
- Original page numbers
- Page-level extraction status
- Page-level language information
- Extraction statistics

Supports the English-Hindi ingestion pipeline.
"""

from pathlib import Path
from typing import Any

import pymupdf

from src.civictrack.ingestion.language_detector import (
    detect_language,
)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be processed."""


def extract_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract text, metadata and language information from a PDF.

    Args:
        pdf_path: Path to the source PDF.

    Returns:
        Dictionary containing document metadata,
        extracted pages and extraction statistics.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the path is invalid or not a PDF.
        PDFExtractionError: If PDF processing fails.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if path.stat().st_size == 0:
        raise ValueError("PDF file is empty.")

    try:
        with pymupdf.open(path) as document:

            if document.is_encrypted:
                raise PDFExtractionError(
                    "Encrypted PDFs are not supported."
                )

            total_pages = document.page_count

            if total_pages == 0:
                raise PDFExtractionError(
                    "PDF contains no pages."
                )

            metadata = document.metadata or {}
            pages = []

            for page_index, page in enumerate(document):

                extracted_text = page.get_text("text")
                cleaned_text = extracted_text.strip()

                is_empty = not bool(cleaned_text)

                if is_empty:
                    language_result = {
                        "language": "unknown",
                        "confidence": 0.0,
                    }
                else:
                    language_result = detect_language(cleaned_text)

                pages.append({
                    "page_number": page_index + 1,
                    "text": cleaned_text,
                    "character_count": len(cleaned_text),
                    "is_empty": is_empty,
                    "content_type": (
                        "text"
                        if not is_empty
                        else "no_extractable_text"
                    ),
                    "language": language_result["language"],
                    "language_confidence": (
                        language_result["confidence"]
                    ),
                })

            total_characters = sum(
                page["character_count"]
                for page in pages
            )

            empty_pages = sum(
                page["is_empty"]
                for page in pages
            )

            language_counts = {}

            for page in pages:
                language = page["language"]

                language_counts[language] = (
                    language_counts.get(language, 0) + 1
                )

            return {
                "document": {
                    "file_name": path.name,
                    "file_path": str(path.resolve()),
                    "file_size_bytes": path.stat().st_size,
                    "title": metadata.get("title") or path.stem,
                    "author": metadata.get("author"),
                    "subject": metadata.get("subject"),
                    "creator": metadata.get("creator"),
                    "producer": metadata.get("producer"),
                    "creation_date": metadata.get("creationDate"),
                    "modification_date": metadata.get("modDate"),
                },

                "statistics": {
                    "total_pages": total_pages,
                    "pages_with_text": total_pages - empty_pages,
                    "empty_pages": empty_pages,
                    "total_characters": total_characters,
                    "language_counts": language_counts,
                },

                "pages": pages,
            }

    except PDFExtractionError:
        raise

    except Exception as exc:
        raise PDFExtractionError(
            f"Failed to extract PDF: {exc}"
        ) from exc
