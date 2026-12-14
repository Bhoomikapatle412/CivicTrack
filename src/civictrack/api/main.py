"""ASGI entry point for the CivicTrack API."""

import os

from src.civictrack.api.app import create_app


# Expensive local dependencies are loaded only when the operator explicitly
# opts in with CIVICTRACK_AUTO_CONFIGURE=true.
app = create_app(
    configure_runtime=os.getenv(
        "CIVICTRACK_AUTO_CONFIGURE",
        "false",
    ).strip().casefold() in {"1", "true", "yes", "on"}
)
