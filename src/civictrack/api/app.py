"""FastAPI application factory for CivicTrack."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from src.civictrack.api.routes import router
from src.civictrack.api.schemas import HealthResponse


def create_app(qa_service: Any | None = None) -> FastAPI:
    """
    Create a CivicTrack API application.

    The QA service is injected by the runtime composition layer. Keeping it
    optional allows the API contract and health endpoint to be tested without
    downloading embedding models, opening Qdrant, or calling Gemini.
    """
    app = FastAPI(
        title="CivicTrack API",
        description=(
            "Bilingual civic information API for grounded answers backed by "
            "retrieved public-service documents."
        ),
        version="0.1.0",
    )
    app.state.qa_service = qa_service

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["health"],
        summary="Check API process health",
    )
    def health() -> dict[str, Any]:
        """Return liveness separately from QA-service readiness."""
        return {
            "status": "ok",
            "qa_service_configured": app.state.qa_service is not None,
        }

    app.include_router(router)
    return app
