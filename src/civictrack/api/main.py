"""ASGI entry point for the CivicTrack API."""

from src.civictrack.api.app import (
    _runtime_enabled_from_environment,
    create_app,
)


# Expensive local dependencies are loaded only when the operator explicitly
# opts in with CIVICTRACK_AUTO_CONFIGURE=true.
app = create_app(
    configure_runtime=_runtime_enabled_from_environment(),
)
