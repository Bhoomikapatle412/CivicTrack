"""Provider contracts for CivicTrack text generation."""

from __future__ import annotations

from typing import Any, Protocol


class GenerationProviderError(RuntimeError):
    """Raised when a configured text-generation provider cannot respond."""


class JSONGenerationProvider(Protocol):
    """Minimal interface required by the grounded answer orchestrator."""

    def generate_json(
        self,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        """Generate one JSON-formatted response matching the supplied schema."""
        ...
