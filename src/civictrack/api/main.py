"""ASGI entry point for the CivicTrack API."""

from src.civictrack.api.app import create_app


# The runtime composition layer will inject the configured QA service.
# The API starts without it so health checks and API documentation remain
# available; POST /api/v1/ask returns HTTP 503 until it is configured.
app = create_app()
