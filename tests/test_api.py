import unittest

from fastapi.testclient import TestClient

from src.civictrack.api.app import create_app
from src.civictrack.embeddings.service import EmbeddingError
from src.civictrack.generation.answer import GroundedAnswerError
from src.civictrack.generation.provider import GenerationProviderError
from src.civictrack.vectorstore.qdrant_store import VectorStoreError


class FakeQAService:
    def __init__(self, result=None, error=None):
        self.result = result or {
            "query": "How can I register a complaint?",
            "response_language": "en",
            "retrieved_count": 1,
            "answer": "Use the portal to register a complaint. [C1]",
            "insufficient_evidence": False,
            "citation_ids": ["C1"],
            "citations": [
                {
                    "citation_id": "C1",
                    "chunk_id": "chunk-001",
                    "document_id": "nidaan-manual",
                    "document_title": "NIDAAN Citizen User Manual",
                    "source_file_name": "nidaan-manual.pdf",
                    "source_url": "https://example.gov/manual.pdf",
                    "source_authority": "Government of Chhattisgarh",
                    "source_sha256": "a" * 64,
                    "version": "1",
                    "page_numbers": [9, 10],
                    "section": "Complaint Registration",
                    "language": "en",
                }
            ],
        }
        self.error = error
        self.calls = []

    def ask(self, question, **kwargs):
        self.calls.append({"question": question, **kwargs})
        if self.error:
            raise self.error
        return {
            **self.result,
            "query": question,
            "response_language": kwargs.get("response_language") or "en",
        }


class TestCivicTrackAPI(unittest.TestCase):
    def setUp(self):
        self.qa_service = FakeQAService()
        self.app = create_app(self.qa_service)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()

    def test_health_endpoint_reports_configured_service(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "qa_service_configured": True,
            },
        )

    def test_health_endpoint_reports_unconfigured_service(self):
        client = TestClient(create_app())
        try:
            response = client.get("/health")
        finally:
            client.close()

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["qa_service_configured"])

    def test_ask_endpoint_returns_grounded_answer_and_citations(self):
        response = self.client.post(
            "/api/v1/ask",
            json={"question": "How can I register a complaint?"},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(
            payload["answer"],
            "Use the portal to register a complaint. [C1]",
        )
        self.assertEqual(payload["citation_ids"], ["C1"])
        self.assertEqual(payload["citations"][0]["page_numbers"], [9, 10])
        self.assertEqual(
            self.qa_service.calls[0]["question"],
            "How can I register a complaint?",
        )

    def test_api_does_not_expose_internal_source_hash(self):
        response = self.client.post(
            "/api/v1/ask",
            json={"question": "How can I register a complaint?"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("source_sha256", response.json()["citations"][0])
        self.assertNotIn("chunk_id", response.json()["citations"][0])

    def test_hindi_request_and_response_language_are_supported(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "शिकायत कैसे दर्ज करें?",
                "response_language": "hi",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["response_language"], "hi")
        self.assertEqual(
            self.qa_service.calls[0]["response_language"],
            "hi",
        )

    def test_optional_filters_and_top_k_are_forwarded(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "Complaint process",
                "document_id": "nidaan-manual",
                "retrieval_language": "en",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        call = self.qa_service.calls[0]
        self.assertEqual(call["document_id"], "nidaan-manual")
        self.assertEqual(call["retrieval_language"], "en")
        self.assertEqual(call["top_k"], 3)

    def test_question_is_trimmed_before_processing(self):
        response = self.client.post(
            "/api/v1/ask",
            json={"question": "  Complaint process  "},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.qa_service.calls[0]["question"],
            "Complaint process",
        )

    def test_empty_question_is_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={"question": "   "},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.qa_service.calls, [])

    def test_question_over_maximum_length_is_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={"question": "x" * 2001},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.qa_service.calls, [])

    def test_invalid_response_language_is_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "Question",
                "response_language": "fr",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_retrieval_language_is_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "Question",
                "retrieval_language": "fr",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_document_id_is_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "Question",
                "document_id": "../outside",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_top_k_out_of_range_is_rejected(self):
        for top_k in (0, 11):
            with self.subTest(top_k=top_k):
                response = self.client.post(
                    "/api/v1/ask",
                    json={
                        "question": "Question",
                        "top_k": top_k,
                    },
                )
                self.assertEqual(response.status_code, 422)

    def test_unknown_request_fields_are_rejected(self):
        response = self.client.post(
            "/api/v1/ask",
            json={
                "question": "Question",
                "submit_complaint": True,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_unconfigured_service_returns_503(self):
        client = TestClient(create_app())
        try:
            response = client.post(
                "/api/v1/ask",
                json={"question": "Question"},
            )
        finally:
            client.close()

        self.assertEqual(response.status_code, 503)

    def test_generation_errors_return_502(self):
        for error in (
            GroundedAnswerError("invalid generated answer"),
            GenerationProviderError("provider unavailable"),
        ):
            with self.subTest(error=type(error).__name__):
                app = create_app(FakeQAService(error=error))
                client = TestClient(app)
                try:
                    response = client.post(
                        "/api/v1/ask",
                        json={"question": "Question"},
                    )
                finally:
                    client.close()

                self.assertEqual(response.status_code, 502)
                self.assertNotIn("invalid generated answer", response.text)
                self.assertNotIn("provider unavailable", response.text)

    def test_retrieval_errors_return_503(self):
        for error in (
            EmbeddingError("model unavailable"),
            VectorStoreError("database unavailable"),
        ):
            with self.subTest(error=type(error).__name__):
                app = create_app(FakeQAService(error=error))
                client = TestClient(app)
                try:
                    response = client.post(
                        "/api/v1/ask",
                        json={"question": "Question"},
                    )
                finally:
                    client.close()

                self.assertEqual(response.status_code, 503)
                self.assertNotIn("database unavailable", response.text)

    def test_unexpected_errors_return_generic_500(self):
        app = create_app(FakeQAService(error=RuntimeError("secret detail")))
        client = TestClient(app, raise_server_exceptions=False)
        try:
            response = client.post(
                "/api/v1/ask",
                json={"question": "Question"},
            )
        finally:
            client.close()

        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret detail", response.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
