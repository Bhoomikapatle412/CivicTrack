# FastAPI Backend Boundary

## Purpose

The FastAPI layer exposes CivicTrack's framework-independent question-answer
service through a versioned HTTP API. It does not contain retrieval, vector
search, model prompts, or complaint-submission logic.

## Endpoints

### `GET /health`

Returns process liveness and whether a QA service has been injected.

A healthy HTTP process does not necessarily mean the retrieval and generation
dependencies are configured. The `qa_service_configured` field makes that
distinction explicit.

### `POST /api/v1/ask`

Accepts a JSON request with:

- `question`: required, 1-2,000 characters after trimming.
- `response_language`: optional `en` or `hi`; omitted means detection.
- `retrieval_language`: optional indexed-passage language filter.
- `document_id`: optional safe document identifier.
- `top_k`: optional, defaults to 5, range 1-10.

The response contains the answer, response language, retrieved count,
insufficient-evidence flag, citation IDs, and citation metadata. Internal
chunk IDs and source fingerprints are not exposed.

## Dependency injection

`create_app(qa_service=None)` accepts a configured
`CivicTrackQAService`. This keeps API tests independent from model downloads,
Qdrant files, and Gemini credentials.

The module-level ASGI application starts without a configured QA service.
The health check and OpenAPI documentation remain accessible, while
`POST /api/v1/ask` responds with HTTP 503 until runtime composition injects
the service. Local document/model startup wiring is a separate step.

## Error handling

- HTTP 422: invalid request data.
- HTTP 502: grounded answer or generation provider failure.
- HTTP 503: QA service not configured or retrieval dependency unavailable.
- HTTP 500: unexpected internal error with a generic public message.

Sensitive internal error messages are logged server-side and not returned
to the API caller.

## Run locally

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the API:

```powershell
python -m uvicorn src.civictrack.api.main:app --reload
```

Interactive API documentation is available at `/docs`; alternate
documentation is available at `/redoc`.

The application starts without model initialization. The answer endpoint
remains unavailable until the runtime QA service is configured.

## Tests

The API tests use FastAPI's in-process `TestClient` and an injected fake
service. They do not start a network server, initialize embeddings, open
Qdrant, or call Gemini.

## Scope boundary

CivicTrack is an independent civic information assistant. The API only
answers questions against indexed public-service information. It does not
submit complaints or provide live complaint tracking.
