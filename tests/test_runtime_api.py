import unittest
from fastapi.testclient import TestClient

from src.civictrack.api.app import create_app


class FakeQAService:
    def ask(self, question, **kwargs):
        return {
            "query": question,
            "response_language": kwargs.get("response_language") or "en",
            "retrieved_count": 0,
            "answer": "No evidence found.",
            "insufficient_evidence": True,
            "citation_ids": [],
            "citations": [],
        }


class FakeRuntime:
    def __init__(self):
        self.qa_service = FakeQAService()
        self.closed = False

    def close(self):
        self.closed = True


class TestRuntimeApplicationLifecycle(unittest.TestCase):
    def test_runtime_factory_is_called_on_startup_and_closed_on_shutdown(self):
        created = []

        def factory():
            runtime = FakeRuntime()
            created.append(runtime)
            return runtime

        app = create_app(
            configure_runtime=True,
            runtime_factory=factory,
        )

        with TestClient(app) as client:
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].closed)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["qa_service_configured"])

            response = client.post(
                "/api/v1/ask",
                json={"question": "Where can I find civic information?"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["insufficient_evidence"])

        self.assertTrue(created[0].closed)
        self.assertIsNone(app.state.qa_service)
        self.assertIsNone(app.state.runtime_resources)

    def test_runtime_is_not_loaded_by_default(self):
        def unexpected_factory():
            raise AssertionError("Runtime factory must not be called.")

        app = create_app(runtime_factory=unexpected_factory)

        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertFalse(health.json()["qa_service_configured"])

            response = client.post(
                "/api/v1/ask",
                json={"question": "Question"},
            )
            self.assertEqual(response.status_code, 503)

    def test_runtime_configuration_failure_prevents_startup(self):
        def failing_factory():
            raise RuntimeError("missing local runtime resources")

        app = create_app(
            configure_runtime=True,
            runtime_factory=failing_factory,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "missing local runtime resources",
        ):
            with TestClient(app):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
