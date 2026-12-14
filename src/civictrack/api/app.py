"""FastAPI application factory for CivicTrack."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI

from src.civictrack.api.routes import router
from src.civictrack.api.schemas import HealthResponse


def _runtime_enabled_from_environment() -> bool:
    """Interpret the explicit opt-in flag for loading local runtime resources."""
    value = os.getenv("CIVICTRACK_AUTO_CONFIGURE", "false")
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def create_app(
    qa_service: Any | None = None,
    *,
    configure_runtime: bool = False,
    runtime_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """
    Create the CivicTrack API application.

    Runtime composition is opt-in. This keeps imports, API contract tests,
    health checks, and OpenAPI generation independent from model downloads,
    local Qdrant files, and Gemini credentials.
    """
    if qa_service is not None and configure_runtime:
        raise ValueError(
            "Pass either qa_service or configure_runtime=True, not both."
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = None
        try:
            if configure_runtime and app.state.qa_service is None:
                if runtime_factory is None:
                    from src.civictrack.api.runtime import build_runtime

                    factory = build_runtime
                else:
                    factory = runtime_factory

                runtime = factory()
                app.state.qa_service = runtime.qa_service
                app.state.runtime_resources = runtime

            yield
        finally:
            if runtime is not None:
                try:
                    runtime.close()
                finally:
                    app.state.qa_service = None
                    app.state.runtime_resources = None

    app = FastAPI(
        title="CivicTrack API",
        description=(
            "Bilingual civic information API for grounded answers backed by "
            "retrieved public-service documents."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.qa_service = qa_service
    app.state.runtime_resources = None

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
