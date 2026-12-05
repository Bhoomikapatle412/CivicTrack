
import unittest

from src.civictrack.ingestion.chunker import (
    DocumentChunker,
    ChunkingError,
)


class TestDocumentChunker(unittest.TestCase):

    def setUp(self):
        self.chunker = DocumentChunker(
            target_tokens=100,
            max_tokens=150,
            overlap_tokens=20,
            min_tokens=10,
        )

    def test_basic_chunk_creation(self):
        pages = [{
            "page_number": 1,
            "text": (
                "1. INTRODUCTION\n\n"
                "CivicTrack helps citizens understand "
                "municipal services and complaint procedures."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0]["document_id"], "test-document")
        self.assertEqual(chunks[0]["section"], "1. INTRODUCTION")

    def test_page_numbers_are_preserved(self):
        pages = [{
            "page_number": 4,
            "text": "2. GETTING STARTED\n\nLogin to the portal.",
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertIn(4, chunks[0]["page_numbers"])

    def test_language_is_preserved(self):
        pages = [{
            "page_number": 1,
            "text": "1. परिचय\n\nयह एक परीक्षण है।",
            "language": "hi",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertEqual(chunks[0]["language"], "hi")

    def test_empty_document(self):
        chunks = self.chunker.chunk_document(
            [],
            "empty-document",
        )

        self.assertEqual(chunks, [])

    def test_empty_page_is_skipped(self):
        pages = [{
            "page_number": 1,
            "text": "",
            "language": "unknown",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertEqual(chunks, [])

    def test_token_limit(self):
        long_text = "CivicTrack provides municipal information. " * 100

        pages = [{
            "page_number": 1,
            "text": "1. INTRODUCTION\n\n" + long_text,
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertLessEqual(
                chunk["token_count"],
                self.chunker.max_tokens,
            )

    def test_invalid_document_id(self):
        with self.assertRaises(ValueError):
            self.chunker.chunk_document([], "")

    def test_invalid_pages_type(self):
        with self.assertRaises(TypeError):
            self.chunker.chunk_document(
                "invalid",
                "test-document",
            )

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            DocumentChunker(
                target_tokens=200,
                max_tokens=100,
            )

    def test_table_of_contents_page_is_skipped(self):
        pages = [{
            "page_number": 2,
            "text": (
                "Table of Contents\n\n"
                "1. INTRODUCTION ........................ 3\n"
                "2. GETTING STARTED ..................... 4\n"
                "3. REGISTER A COMPLAINT ................ 6\n"
                "4. TRACK COMPLAINT STATUS .............. 11"
            ),
            "language": "en",
        }, {
            "page_number": 3,
            "text": (
                "1. INTRODUCTION\n\n"
                "NIDAAN is a grievance redressal platform."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "nidaan-manual",
        )

        combined_text = " ".join(
            chunk["text"] for chunk in chunks
        )

        self.assertNotIn("Table of Contents", combined_text)
        self.assertNotIn("GETTING STARTED", combined_text)
        self.assertTrue(
            all(2 not in chunk["page_numbers"] for chunk in chunks)
        )

    def test_numbered_heading_updates_section(self):
        pages = [{
            "page_number": 1,
            "text": (
                "3. REGISTER A COMPLAINT\n\n"
                "Complaint registration has three steps.\n\n"
                "3.1 STEP 1: BASIC INFORMATION\n\n"
                "Enter the citizen's basic information.\n\n"
                "3.2 STEP 2: COMPLAINT LOCATION DETAILS\n\n"
                "Enter the location of the issue."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        sections = [chunk["section"] for chunk in chunks]

        self.assertIn("3. REGISTER A COMPLAINT", sections)
        self.assertIn("3.1 STEP 1: BASIC INFORMATION", sections)
        self.assertIn(
            "3.2 STEP 2: COMPLAINT LOCATION DETAILS",
            sections,
        )

    def test_title_style_heading_updates_section(self):
        pages = [{
            "page_number": 1,
            "text": (
                "4. TRACK COMPLAINT STATUS\n\n"
                "Citizens can check complaint progress.\n\n"
                "Post-Resolution Options for Citizens\n\n"
                "Citizens can provide feedback after resolution."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        sections = [chunk["section"] for chunk in chunks]

        self.assertIn(
            "Post-Resolution Options for Citizens",
            sections,
        )

    def test_heading_line_does_not_absorb_following_content(self):
        pages = [{
            "page_number": 1,
            "text": (
                "4. TRACK COMPLAINT STATUS\n\n"
                "Go to the homepage and enter your docket number."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        self.assertEqual(
            chunks[0]["section"],
            "4. TRACK COMPLAINT STATUS",
        )
        self.assertIn(
            "enter your docket number",
            chunks[0]["text"],
        )

    def test_page_references_do_not_include_unrelated_pages(self):
        pages = [{
            "page_number": 1,
            "text": (
                "1. INTRODUCTION\n\n"
                "This is introductory information about "
                "municipal services and civic issues."
            ),
            "language": "en",
        }, {
            "page_number": 2,
            "text": (
                "This page explains the citizen registration "
                "process and the information required."
            ),
            "language": "en",
        }, {
            "page_number": 3,
            "text": (
                "This page explains how citizens can track "
                "their submitted complaints."
            ),
            "language": "en",
        }]

        chunker = DocumentChunker(
            target_tokens=20,
            max_tokens=80,
            overlap_tokens=5,
            min_tokens=5,
        )

        chunks = chunker.chunk_document(
            pages,
            "test-document",
        )

        for chunk in chunks:
            self.assertTrue(
                all(
                    page_number in {1, 2, 3}
                    for page_number in chunk["page_numbers"]
                )
            )

    def test_all_chunks_have_valid_token_counts(self):
        pages = [{
            "page_number": 1,
            "text": (
                "1. INTRODUCTION\n\n"
                + (
                    "CivicTrack helps citizens access "
                    "municipal service information. "
                ) * 80
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        for chunk in chunks:
            self.assertEqual(
                chunk["token_count"],
                self.chunker.count_tokens(chunk["text"]),
            )
            self.assertLessEqual(
                chunk["token_count"],
                self.chunker.max_tokens,
            )

    def test_invalid_page_number(self):
        pages = [{
            "page_number": 0,
            "text": "Some content.",
            "language": "en",
        }]

        with self.assertRaises(ChunkingError):
            self.chunker.chunk_document(
                pages,
                "test-document",
            )

    def test_non_dictionary_page_is_rejected(self):
        with self.assertRaises(ChunkingError):
            self.chunker.chunk_document(
                ["invalid page"],
                "test-document",
            )

    def test_bullet_point_is_not_detected_as_heading(self):
        pages = [{
            "page_number": 1,
            "text": (
                "1. INTRODUCTION\n\n"
                "Citizens can access the portal using these steps:\n\n"
                "• Select Citizen\n"
                "• Enter the Mobile Number\n"
                "The user can then continue to the login process."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        sections = [chunk["section"] for chunk in chunks]
        combined_text = " ".join(
            chunk["text"] for chunk in chunks
        )

        self.assertTrue(
            all(section == "1. INTRODUCTION" for section in sections)
        )
        self.assertIn("• Select Citizen", combined_text)
        self.assertIn("• Enter the Mobile Number", combined_text)

    def test_figure_caption_is_not_detected_as_heading(self):
        pages = [{
            "page_number": 1,
            "text": (
                "1. INTRODUCTION\n\n"
                "Citizens can view their submitted complaints.\n\n"
                "Fig: Citizen Dashboard View\n\n"
                "The dashboard displays complaint details and status."
            ),
            "language": "en",
        }]

        chunks = self.chunker.chunk_document(
            pages,
            "test-document",
        )

        sections = [chunk["section"] for chunk in chunks]
        combined_text = " ".join(
            chunk["text"] for chunk in chunks
        )

        self.assertTrue(
            all(section == "1. INTRODUCTION" for section in sections)
        )
        self.assertIn("Fig: Citizen Dashboard View", combined_text)
        self.assertIn(
            "The dashboard displays complaint details and status.",
            combined_text,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
