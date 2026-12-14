import unittest
from unittest.mock import patch

from src.civictrack.generation.gemini import GeminiProvider
from src.civictrack.generation.provider import GenerationProviderError


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response or FakeResponse('{"ok": true}')
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, models):
        self.models = models
        self.closed = False

    def close(self):
        self.closed = True


class TestGeminiProvider(unittest.TestCase):
    def setUp(self):
        self.models = FakeModels()
        self.client = FakeClient(self.models)
        self.provider = GeminiProvider(
            client=self.client,
            model_name="test-model",
            temperature=0.1,
            max_output_tokens=256,
        )

    def test_generate_json_calls_sdk_with_json_schema(self):
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }

        result = self.provider.generate_json("test prompt", schema)

        self.assertEqual(result, '{"ok": true}')
        self.assertEqual(len(self.models.calls), 1)
        call = self.models.calls[0]
        self.assertEqual(call["model"], "test-model")
        self.assertEqual(call["contents"], "test prompt")
        self.assertEqual(
            call["config"]["response_mime_type"],
            "application/json",
        )
        self.assertEqual(call["config"]["response_schema"], schema)
        self.assertEqual(call["config"]["temperature"], 0.1)
        self.assertEqual(call["config"]["max_output_tokens"], 256)

    def test_empty_model_response_is_rejected(self):
        provider = GeminiProvider(
            client=FakeClient(FakeModels(response=FakeResponse("  ")))
        )

        with self.assertRaises(GenerationProviderError):
            provider.generate_json("prompt", {"type": "object"})

    def test_sdk_errors_are_wrapped(self):
        provider = GeminiProvider(
            client=FakeClient(FakeModels(error=RuntimeError("network error")))
        )

        with self.assertRaises(GenerationProviderError):
            provider.generate_json("prompt", {"type": "object"})

    def test_invalid_prompt_and_schema_are_rejected(self):
        with self.assertRaises(ValueError):
            self.provider.generate_json(" ", {"type": "object"})
        with self.assertRaises(ValueError):
            self.provider.generate_json("prompt", {})

    def test_missing_api_key_is_reported_without_importing_sdk(self):
        with patch.dict(
            "os.environ",
            {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                GeminiProvider()

    def test_close_closes_the_sdk_client(self):
        self.provider.close()
        self.assertTrue(self.client.closed)

    def test_invalid_model_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            GeminiProvider(client=self.client, model_name=" ")
        with self.assertRaises(ValueError):
            GeminiProvider(client=self.client, temperature=2.1)
        with self.assertRaises(ValueError):
            GeminiProvider(client=self.client, max_output_tokens=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
