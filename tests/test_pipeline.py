
import unittest
from unittest.mock import patch

from src.civictrack.ingestion.pipeline import (
    ingest_pdf,
    DocumentIngestionError,
)


class FakeChunker:

    def chunk_document(self, pages, document_id):
        return [
            {
                "chunk_id": "chunk-001",
                "document_id": document_id,
                "chunk_index": 0,
                "section": "1. INTRODUCTION",
                "page_numbers": [1],
                "language": "en",
                "text": pages[0]["normalized_text"],
                "token_count": 10,
                "metadata": {},
            }
        ]


class TestDocumentIngestionPipeline(unittest.TestCase):

    def setUp(self):
        self.extraction_result = {
            "document": {
                "file_name": "test.pdf",
                "file_path": "/documents/test.pdf",
                "file_size_bytes": 1024,
                "title": "Test Document",
            },
            "statistics": {
                "total_pages": 1,
                "pages_with_text": 1,
                "empty_pages": 0,
                "total_characters": 50,
                "language_counts": {
                    "en": 1,
                },
            },
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "  1. INTRODUCTION  \n\n"
                        "CivicTrack provides civic information. "
                    ),
                    "character_count": 50,
                    "is_empty": False,
                    "content_type": "text",
                    "language": "en",
                    "language_confidence": 1.0,
                }
            ],
        }

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_successful_pipeline_execution(self, mock_extract):
        mock_extract.return_value = self.extraction_result

        result = ingest_pdf(
            "test.pdf",
            "test-document",
            chunker=FakeChunker(),
        )

        self.assertEqual(
            result["document"]["document_id"],
            "test-document",
        )

        self.assertEqual(
            result["extraction_statistics"]["total_pages"],
            1,
        )

        self.assertEqual(
            result["normalization_statistics"][
                "pages_with_normalized_text"
            ],
            1,
        )

        self.assertEqual(
            result["chunk_statistics"]["total_chunks"],
            1,
        )

        self.assertEqual(
            len(result["chunks"]),
            1,
        )

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_normalized_text_is_added_without_overwriting_original(
        self,
        mock_extract,
    ):
        mock_extract.return_value = self.extraction_result

        result = ingest_pdf(
            "test.pdf",
            "test-document",
            chunker=FakeChunker(),
        )

        page = result["pages"][0]

        self.assertIn("text", page)
        self.assertIn("normalized_text", page)

        self.assertNotEqual(
            page["text"],
            page["normalized_text"],
        )

        self.assertEqual(
            page["page_number"],
            1,
        )

        self.assertEqual(
            page["language"],
            "en",
        )

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_document_metadata_is_preserved(self, mock_extract):
        mock_extract.return_value = self.extraction_result

        result = ingest_pdf(
            "test.pdf",
            "test-document",
            chunker=FakeChunker(),
        )

        self.assertEqual(
            result["document"]["title"],
            "Test Document",
        )

        self.assertEqual(
            result["document"]["file_name"],
            "test.pdf",
        )

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_chunk_statistics_are_calculated(self, mock_extract):
        mock_extract.return_value = self.extraction_result

        result = ingest_pdf(
            "test.pdf",
            "test-document",
            chunker=FakeChunker(),
        )

        statistics = result["chunk_statistics"]

        self.assertEqual(statistics["total_chunks"], 1)
        self.assertEqual(statistics["total_chunk_tokens"], 10)
        self.assertEqual(statistics["average_chunk_tokens"], 10)
        self.assertEqual(
            statistics["language_distribution"],
            {"en": 1},
        )

    def test_empty_document_id_is_rejected(self):
        with self.assertRaises(ValueError):
            ingest_pdf(
                "test.pdf",
                "",
                chunker=FakeChunker(),
            )

    def test_non_string_document_id_is_rejected(self):
        with self.assertRaises(TypeError):
            ingest_pdf(
                "test.pdf",
                123,
                chunker=FakeChunker(),
            )

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_extraction_errors_are_propagated(self, mock_extract):
        mock_extract.side_effect = FileNotFoundError(
            "PDF not found."
        )

        with self.assertRaises(FileNotFoundError):
            ingest_pdf(
                "missing.pdf",
                "test-document",
                chunker=FakeChunker(),
            )

    @patch("src.civictrack.ingestion.pipeline.extract_pdf")
    def test_unexpected_errors_are_wrapped(self, mock_extract):
        mock_extract.side_effect = RuntimeError(
            "Unexpected extraction failure."
        )

        with self.assertRaises(DocumentIngestionError):
            ingest_pdf(
                "test.pdf",
                "test-document",
                chunker=FakeChunker(),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
