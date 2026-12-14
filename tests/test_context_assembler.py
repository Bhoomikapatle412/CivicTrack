import unittest

from src.civictrack.generation.context import (
    ContextAssembler,
    ContextAssemblyError,
)


class TestContextAssembler(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {
                "chunk_id": "chunk-001",
                "document_id": "nidaan-manual",
                "document_title": "NIDAAN Citizen User Manual",
                "source_file_name": "nidaan-manual.pdf",
                "source_url": "https://example.gov/manual.pdf",
                "source_authority": "Government of Chhattisgarh",
                "source_sha256": "a" * 64,
                "version": "1",
                "chunk_index": 0,
                "section": "Complaint Registration",
                "page_numbers": [9, 10],
                "language": "en",
                "text": "Citizens can register a complaint using the portal.",
                "rrf_score": 0.0328,
            },
            {
                "chunk_id": "chunk-002",
                "document_id": "nidaan-manual",
                "document_title": "NIDAAN Citizen User Manual",
                "source_file_name": "nidaan-manual.pdf",
                "source_sha256": "a" * 64,
                "chunk_index": 1,
                "section": "Complaint Tracking",
                "page_numbers": [11],
                "language": "en",
                "text": "Citizens can track a complaint using its docket number.",
                "rrf_score": 0.0317,
            },
        ]

    def test_assembles_passages_and_context(self):
        result = ContextAssembler().assemble(self.candidates)

        self.assertEqual(len(result["passages"]), 2)
        self.assertIn("Citizens can register a complaint", result["context_text"])
        self.assertIn("Citizens can track a complaint", result["context_text"])

    def test_assigns_response_scoped_citation_ids(self):
        result = ContextAssembler().assemble(self.candidates)

        self.assertEqual(list(result["citations"]), ["C1", "C2"])
        self.assertEqual(result["citations"]["C1"]["chunk_id"], "chunk-001")
        self.assertEqual(result["citations"]["C1"]["page_numbers"], [9, 10])

    def test_preserves_source_provenance(self):
        result = ContextAssembler().assemble(self.candidates)
        citation = result["citations"]["C1"]

        self.assertEqual(citation["document_title"], "NIDAAN Citizen User Manual")
        self.assertEqual(
            citation["source_authority"],
            "Government of Chhattisgarh",
        )
        self.assertEqual(
            citation["source_url"],
            "https://example.gov/manual.pdf",
        )
        self.assertEqual(citation["source_sha256"], "a" * 64)

    def test_duplicate_chunks_are_included_only_once(self):
        candidates = self.candidates + [dict(self.candidates[0])]
        result = ContextAssembler().assemble(candidates)

        self.assertEqual(len(result["passages"]), 2)
        self.assertEqual(len(result["citations"]), 2)

    def test_max_passages_is_respected(self):
        result = ContextAssembler(max_passages=1).assemble(self.candidates)

        self.assertEqual(len(result["passages"]), 1)
        self.assertEqual(list(result["citations"]), ["C1"])

    def test_context_character_limit_is_respected(self):
        result = ContextAssembler(
            max_context_characters=150
        ).assemble(self.candidates)

        self.assertLessEqual(len(result["context_text"]), 150)

    def test_oversized_passage_is_not_truncated(self):
        candidate = dict(self.candidates[0])
        candidate["text"] = "A" * 500

        result = ContextAssembler(
            max_context_characters=100
        ).assemble([candidate])

        self.assertEqual(result["passages"], [])
        self.assertEqual(result["context_text"], "")
        self.assertEqual(result["citations"], {})

    def test_duplicate_page_numbers_are_removed(self):
        candidate = dict(self.candidates[0])
        candidate["page_numbers"] = [9, 9, 10, 0, -1, "11", True]

        result = ContextAssembler().assemble([candidate])

        self.assertEqual(result["passages"][0]["page_numbers"], [9, 10])

    def test_missing_page_numbers_are_supported(self):
        candidate = dict(self.candidates[0])
        candidate.pop("page_numbers")

        result = ContextAssembler().assemble([candidate])

        self.assertEqual(result["passages"][0]["page_numbers"], [])
        self.assertIn("Pages: not recorded", result["context_text"])

    def test_empty_candidates_return_empty_context(self):
        result = ContextAssembler().assemble([])

        self.assertEqual(result["passages"], [])
        self.assertEqual(result["context_text"], "")
        self.assertEqual(result["citations"], {})

    def test_candidate_without_chunk_identity_is_rejected(self):
        with self.assertRaises(ContextAssemblyError):
            ContextAssembler().assemble(
                [{"text": "A passage without an ID."}]
            )

    def test_candidate_without_text_is_rejected(self):
        with self.assertRaises(ContextAssemblyError):
            ContextAssembler().assemble(
                [{"chunk_id": "chunk-001", "text": " "}]
            )

    def test_non_list_candidates_are_rejected(self):
        with self.assertRaises(TypeError):
            ContextAssembler().assemble("not a list")

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            ContextAssembler(max_passages=0)

        with self.assertRaises(ValueError):
            ContextAssembler(max_context_characters=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
