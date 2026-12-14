import unittest
from unittest.mock import patch

from src.civictrack.generation.service import CivicTrackQAService


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results if results is not None else []
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return self.results


class FakeAnswerGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, candidates, *, response_language):
        self.calls.append(
            {
                "question": question,
                "candidates": candidates,
                "response_language": response_language,
            }
        )
        return {
            "answer": "Test answer [C1]" if candidates else "No evidence found.",
            "language": response_language,
            "insufficient_evidence": not bool(candidates),
            "citation_ids": ["C1"] if candidates else [],
            "citations": [],
        }


class FakeReranker:
    pass


class TestCivicTrackQAService(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {
                "chunk_id": "chunk-001",
                "text": "Complaint registration information.",
                "page_numbers": [9],
            }
        ]
        self.retriever = FakeRetriever(self.candidates)
        self.generator = FakeAnswerGenerator()
        self.reranker = FakeReranker()
        self.service = CivicTrackQAService(
            self.retriever,
            self.generator,
            reranker=self.reranker,
        )

    @patch(
        "src.civictrack.generation.service.detect_language",
        return_value={"language": "en"},
    )
    def test_ask_connects_retrieval_and_answer_generation(self, _detect):
        result = self.service.ask(
            "  How can I register a complaint?  ",
            document_id="nidaan-manual",
        )

        self.assertEqual(
            self.retriever.calls[0]["query"],
            "How can I register a complaint?",
        )
        self.assertEqual(self.retriever.calls[0]["limit"], 5)
        self.assertEqual(self.retriever.calls[0]["candidate_limit"], 20)
        self.assertEqual(
            self.retriever.calls[0]["document_id"],
            "nidaan-manual",
        )
        self.assertIs(
            self.retriever.calls[0]["reranker"],
            self.reranker,
        )
        self.assertEqual(self.generator.calls[0]["candidates"], self.candidates)
        self.assertEqual(result["retrieved_count"], 1)
        self.assertEqual(result["response_language"], "en")
        self.assertEqual(result["answer"], "Test answer [C1]")

    @patch(
        "src.civictrack.generation.service.detect_language",
        return_value={"language": "hi"},
    )
    def test_detects_hindi_response_language(self, _detect):
        result = self.service.ask("शिकायत कैसे दर्ज करें?")

        self.assertEqual(result["response_language"], "hi")
        self.assertEqual(
            self.generator.calls[0]["response_language"],
            "hi",
        )

    @patch(
        "src.civictrack.generation.service.detect_language",
        return_value={"language": "mixed"},
    )
    def test_mixed_query_defaults_to_english_without_preference(self, _detect):
        result = self.service.ask("Complaint दर्ज कैसे करें?")

        self.assertEqual(result["response_language"], "en")

    def test_explicit_language_overrides_detection(self):
        with patch(
            "src.civictrack.generation.service.detect_language"
        ) as detect:
            result = self.service.ask(
                "How can I register a complaint?",
                response_language="hi",
            )

        detect.assert_not_called()
        self.assertEqual(result["response_language"], "hi")

    def test_retrieval_language_filter_is_forwarded(self):
        self.service.ask(
            "Complaint process",
            response_language="en",
            retrieval_language="en",
        )

        self.assertEqual(self.retriever.calls[0]["language"], "en")

    def test_per_request_limits_override_defaults(self):
        self.service.ask(
            "Complaint process",
            response_language="en",
            top_k=3,
            candidate_limit=12,
        )

        self.assertEqual(self.retriever.calls[0]["limit"], 3)
        self.assertEqual(self.retriever.calls[0]["candidate_limit"], 12)

    def test_no_retrieved_evidence_is_passed_to_generator(self):
        self.retriever.results = []

        result = self.service.ask(
            "How can I register a complaint?",
            response_language="en",
        )

        self.assertEqual(result["retrieved_count"], 0)
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(self.generator.calls[0]["candidates"], [])

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.ask("  ")

    def test_invalid_response_language_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.ask("Question", response_language="fr")

    def test_invalid_retrieval_language_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.ask(
                "Question",
                response_language="en",
                retrieval_language="fr",
            )

    def test_invalid_document_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.ask(
                "Question",
                response_language="en",
                document_id=" ",
            )

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            self.service.ask("Question", response_language="en", top_k=0)

        with self.assertRaises(ValueError):
            self.service.ask(
                "Question",
                response_language="en",
                candidate_limit=True,
            )

    def test_invalid_constructor_dependencies_are_rejected(self):
        with self.assertRaises(TypeError):
            CivicTrackQAService(None, self.generator)

        with self.assertRaises(TypeError):
            CivicTrackQAService(self.retriever, None)

    def test_invalid_retriever_result_is_rejected(self):
        class InvalidRetriever:
            def search(self, query, **kwargs):
                return None

        service = CivicTrackQAService(
            InvalidRetriever(),
            self.generator,
        )

        with self.assertRaises(TypeError):
            service.ask("Question", response_language="en")


if __name__ == "__main__":
    unittest.main(verbosity=2)
