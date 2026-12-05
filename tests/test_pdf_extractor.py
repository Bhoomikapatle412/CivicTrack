
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.civictrack.ingestion.pdf_extractor import (
    extract_pdf,
    PDFExtractionError,
)


class TestPDFExtractor(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_test_pdf(self, file_name="test.pdf"):
        """Create a small PDF containing two pages."""

        pdf_path = self.temp_path / file_name

        with pymupdf.open() as document:

            page1 = document.new_page()
            page1.insert_text(
                (72, 72),
                "CivicTrack PDF extraction test."
            )

            document.new_page()

            document.save(pdf_path)

        return pdf_path

    def test_successful_extraction(self):
        """Check text, page metadata and language detection."""

        pdf_path = self.create_test_pdf()

        result = extract_pdf(pdf_path)

        self.assertEqual(result["statistics"]["total_pages"], 2)
        self.assertEqual(result["statistics"]["pages_with_text"], 1)
        self.assertEqual(result["statistics"]["empty_pages"], 1)

        first_page = result["pages"][0]
        second_page = result["pages"][1]

        self.assertIn(
            "CivicTrack PDF extraction test.",
            first_page["text"]
        )

        self.assertEqual(first_page["content_type"], "text")
        self.assertEqual(first_page["language"], "en")
        self.assertGreater(
            first_page["language_confidence"], 0
        )

        self.assertEqual(
            second_page["content_type"],
            "no_extractable_text"
        )
        self.assertEqual(second_page["language"], "unknown")
        self.assertEqual(second_page["language_confidence"], 0.0)

    def test_page_numbers_are_preserved(self):
        """Check whether original page numbers are maintained."""

        pdf_path = self.create_test_pdf()

        result = extract_pdf(pdf_path)

        page_numbers = [
            page["page_number"]
            for page in result["pages"]
        ]

        self.assertEqual(page_numbers, [1, 2])

    def test_language_statistics(self):
        """Check whether language counts are generated."""

        pdf_path = self.create_test_pdf()

        result = extract_pdf(pdf_path)

        language_counts = result["statistics"]["language_counts"]

        self.assertEqual(language_counts.get("en"), 1)
        self.assertEqual(language_counts.get("unknown"), 1)

    def test_missing_pdf(self):
        """Check whether a missing file raises FileNotFoundError."""

        missing_path = self.temp_path / "missing.pdf"

        with self.assertRaises(FileNotFoundError):
            extract_pdf(missing_path)

    def test_invalid_file_extension(self):
        """Check whether non-PDF files are rejected."""

        invalid_path = self.temp_path / "document.txt"
        invalid_path.write_text("This is not a PDF.")

        with self.assertRaises(ValueError):
            extract_pdf(invalid_path)

    def test_directory_instead_of_file(self):
        """Check whether directory paths are rejected."""

        directory_path = self.temp_path / "folder"
        directory_path.mkdir()

        with self.assertRaises(ValueError):
            extract_pdf(directory_path)

    def test_empty_file(self):
        """Check whether zero-byte files are rejected."""

        empty_path = self.temp_path / "empty.pdf"
        empty_path.touch()

        with self.assertRaises(ValueError):
            extract_pdf(empty_path)

    def test_invalid_pdf_content(self):
        """Check whether corrupted PDF content is rejected."""

        invalid_pdf = self.temp_path / "corrupted.pdf"
        invalid_pdf.write_text("This is not valid PDF content.")

        with self.assertRaises(PDFExtractionError):
            extract_pdf(invalid_pdf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
