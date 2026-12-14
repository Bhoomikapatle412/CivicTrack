import json
import unittest

from src.civictrack.generation.answer import (
    GroundedAnswerError,
    GroundedAnswerGenerator,
)


class FakeProvider:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def generate_json(self, prompt, response_schema):
        self.calls.append(
            {
                "prompt": prompt,
                "response_schema": response_schema,
            }
        )
        if self.error:
            raise self.error
        return json.dumps(self.payload, ensure_ascii=False)


class TestGroundedAnswerGenerator(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {
                "chunk_id": "chunk-001",
                "document_id": "nidaan-manual",
                "document_title": "NIDAAN Citizen User Manual",
                "source_url": "https://example.gov/manual.pdf",
                "source_authority": "Government of Chhattisgarh",
                "source_sha256": "a" * 64,
                "section": "Complaint Registration",
                "page_numbers": [9, 10],
                "language": "en",
                "text": "Citizens can register a complaint using the portal.",
            },
            {
                "chunk_id": "chunk-002",
                "document_id": "nidaan-manual",
                "document_title": "NIDAAN Citizen User Manual",
                "source_sha256": "a" * 64,
                "section": "Complaint Tracking",
                "page_numbers": [11],
                "language": "en",
                "text": "Citizens can track a complaint using its docket number.",
            },
        ]

    def test_generates_answer_with_valid_citation(self):
        provider = FakeProvider(
            {
                "answer": "Use the portal to register a complaint. [C1]",
                "citation_ids": ["C1"],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        result = generator.generate(
            "How can I register a complaint?",
            self.candidates,
        )

        self.assertEqual(
            result["answer"],
            "Use the portal to register a complaint. [C1]",
        )
        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(result["citation_ids"], ["C1"])
        self.assertEqual(result["citations"][0]["page_numbers"], [9, 10])
        self.assertIn("only the evidence passages", provider.calls[0]["prompt"])

    def test_generates_hindi_answer(self):
        provider = FakeProvider(
            {
                "answer": "पोर्टल का उपयोग करके शिकायत दर्ज करें। [C1]",
                "citation_ids": ["C1"],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        result = generator.generate(
            "शिकायत कैसे दर्ज करें?",
            self.candidates,
            response_language="hi",
        )

        self.assertEqual(result["language"], "hi")
        self.assertIn("[C1]", result["answer"])
        self.assertIn("Hindi", provider.calls[0]["prompt"])

    def test_empty_evidence_returns_fallback_without_provider_call(self):
        provider = FakeProvider()
        generator = GroundedAnswerGenerator(provider)

        result = generator.generate(
            "How do I complain?",
            [],
            response_language="en",
        )

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citation_ids"], [])
        self.assertEqual(provider.calls, [])

    def test_empty_evidence_returns_hindi_fallback(self):
        provider = FakeProvider()
        generator = GroundedAnswerGenerator(provider)

        result = generator.generate(
            "मुझे शिकायत करनी है।",
            [],
            response_language="hi",
        )

        self.assertIn("पर्याप्त जानकारी", result["answer"])
        self.assertEqual(provider.calls, [])

    def test_model_can_report_insufficient_evidence(self):
        provider = FakeProvider(
            {
                "answer": "",
                "citation_ids": [],
                "insufficient_evidence": True,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        result = generator.generate("Question?", self.candidates)

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])

    def test_invalid_json_is_rejected(self):
        class InvalidJSONProvider:
            def generate_json(self, prompt, response_schema):
                return "not-json"

        generator = GroundedAnswerGenerator(InvalidJSONProvider())

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_unknown_citation_id_is_rejected(self):
        provider = FakeProvider(
            {
                "answer": "The manual says so. [C9]",
                "citation_ids": ["C9"],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_inline_and_declared_citations_must_match(self):
        provider = FakeProvider(
            {
                "answer": "The manual says so. [C1]",
                "citation_ids": ["C2"],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_duplicate_citation_ids_are_rejected(self):
        provider = FakeProvider(
            {
                "answer": "The manual says so. [C1]",
                "citation_ids": ["C1", "C1"],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_non_json_object_is_rejected(self):
        class ListProvider:
            def generate_json(self, prompt, response_schema):
                return '["not", "an", "object"]'

        generator = GroundedAnswerGenerator(ListProvider())

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_provider_failure_is_reported(self):
        class BrokenProvider:
            def generate_json(self, prompt, response_schema):
                raise RuntimeError("provider unavailable")

        generator = GroundedAnswerGenerator(BrokenProvider())

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)

    def test_invalid_question_and_language_are_rejected(self):
        generator = GroundedAnswerGenerator(FakeProvider())

        with self.assertRaises(ValueError):
            generator.generate(" ", self.candidates)
        with self.assertRaises(ValueError):
            generator.generate(
                "Question?",
                self.candidates,
                response_language="fr",
            )

    def test_nonempty_answer_requires_citations(self):
        provider = FakeProvider(
            {
                "answer": "This answer has no citation.",
                "citation_ids": [],
                "insufficient_evidence": False,
            }
        )
        generator = GroundedAnswerGenerator(provider)

        with self.assertRaises(GroundedAnswerError):
            generator.generate("Question?", self.candidates)


if __name__ == "__main__":
    unittest.main(verbosity=2)
