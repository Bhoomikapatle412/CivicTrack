"""Google Gemini Developer API adapter for CivicTrack."""

from __future__ import annotations

import os
from typing import Any

from src.civictrack.generation.provider import GenerationProviderError


class GeminiProvider:
    """
    Generate schema-constrained JSON using the Google Gen AI Python SDK.

    The SDK is imported lazily so the rest of CivicTrack and its unit tests
    can run without installing the provider dependency or configuring a key.
    """

    DEFAULT_MODEL = "gemini-3.5-flash-lite"
    DEFAULT_TEMPERATURE = 0.2
    DEFAULT_MAX_OUTPUT_TOKENS = 1024

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        client: Any | None = None,
    ) -> None:
        selected_model = (
            model_name
            or os.getenv("CIVICTRACK_GEMINI_MODEL")
            or self.DEFAULT_MODEL
        )
        if not isinstance(selected_model, str) or not selected_model.strip():
            raise ValueError("model_name must be a non-empty string.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise ValueError("temperature must be between 0.0 and 2.0.")

        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer.")

        self.model_name = selected_model.strip()
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens

        if client is not None:
            self.client = client
            return

        selected_api_key = (
            api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if not isinstance(selected_api_key, str) or not selected_api_key.strip():
            raise ValueError(
                "Gemini API key not found. Set GOOGLE_API_KEY or "
                "GEMINI_API_KEY in your environment."
            )

        try:
            from google import genai

            self.client = genai.Client(api_key=selected_api_key.strip())
        except ImportError as exc:
            raise GenerationProviderError(
                "The Google Gen AI SDK is not installed. Install the "
                "project requirements before using Gemini."
            ) from exc
        except Exception as exc:
            raise GenerationProviderError(
                "Unable to initialize the Gemini client."
            ) from exc

    def generate_json(
        self,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        """Request JSON output from Gemini and return the raw response text."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        if not isinstance(response_schema, dict) or not response_schema:
            raise ValueError("response_schema must be a non-empty dictionary.")

        config = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise GenerationProviderError(
                "Gemini generation failed. Check API access, model availability, "
                "quota, and network connectivity."
            ) from exc

        response_text = getattr(response, "text", None)
        if not isinstance(response_text, str) or not response_text.strip():
            raise GenerationProviderError(
                "Gemini returned an empty or non-text response."
            )

        return response_text.strip()

    def close(self) -> None:
        """Close the underlying SDK client when it supports explicit cleanup."""
        close_method = getattr(self.client, "close", None)
        if callable(close_method):
            close_method()
