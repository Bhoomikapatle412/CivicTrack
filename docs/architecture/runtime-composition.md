# Local Runtime Composition

## Purpose

The runtime composition module connects the implemented CivicTrack layers
using local processed documents and the persistent Qdrant vector index.

It constructs:

1. The selected processed document artifact.
2. The multilingual E5 embedding service.
3. The existing local Qdrant vector store.
4. A BM25 retriever with the selected document's metadata.
5. The hybrid retriever with RRF fusion.
6. The Gemini JSON generation provider.
7. The grounded answer generator and `CivicTrackQAService`.

The multilingual cross-encoder is not loaded by default. The current small
pilot evaluation did not show a benefit over the hybrid RRF ranking.

## Required local resources

Before runtime startup:

- Run the NIDAAN ingestion pipeline and keep one selected processed JSON
  artifact under `data/processed/nidaan-citizen-manual-en/`.
- Run `python -m tests.run_nidaan_vector_index` to populate the local
  `data/vector_db/` Qdrant collection.
- Configure a Gemini API key in the process environment.

Runtime startup verifies that the Qdrant collection contains vectors for
the exact document ID and SHA-256 source version loaded from the artifact.
It will not silently use a vector index for a different source version and
will not automatically rewrite or re-index user data.

If zero or multiple processed versions are present, startup stops with an
actionable configuration error. Select the intended JSON artifact before
starting the service.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CIVICTRACK_AUTO_CONFIGURE` | `false` | Opt in to loading runtime resources on API startup |
| `CIVICTRACK_DOCUMENT_ID` | `nidaan-citizen-manual-en` | Processed document identifier |
| `CIVICTRACK_PROCESSED_ROOT` | `data/processed` | Root directory for processed JSON artifacts |
| `CIVICTRACK_QDRANT_PATH` | `data/vector_db` | Local Qdrant persistence directory |
| `CIVICTRACK_QDRANT_COLLECTION` | `civictrack_documents` | Qdrant collection |
| `CIVICTRACK_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Query embedding model |
| `CIVICTRACK_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini generation model |
| `GOOGLE_API_KEY` | none | Gemini Developer API key |
| `GEMINI_API_KEY` | none | Alternative Gemini key variable |

The API key is never stored in project source files or returned by an endpoint.
Do not commit it to Git.

## Start the configured API in PowerShell

Set the API key for the current PowerShell session:

```powershell
$env:GOOGLE_API_KEY = "YOUR_API_KEY"
$env:CIVICTRACK_AUTO_CONFIGURE = "true"
python -m uvicorn src.civictrack.api.main:app --reload
```

The first startup may load the embedding model into memory. Keep the terminal
running while testing the API. The local embedding and Qdrant components do
not require a paid hosted vector database.

Open `http://127.0.0.1:8000/docs` for the interactive API documentation
and `http://127.0.0.1:8000/health` for runtime status.

To stop the server, press `Ctrl+C`. On shutdown, the runtime closes its
Qdrant and Gemini clients.

## Start without loading models

For API contract tests or documentation-only inspection, leave
`CIVICTRACK_AUTO_CONFIGURE` unset or set it to `false`. The process health
endpoint remains available. The ask endpoint returns HTTP 503 because no QA
service is configured.

## Tests

`tests/test_runtime.py` validates environment parsing, artifact version
selection, source-hash matching, Qdrant index verification, component wiring,
and cleanup using mocks. `tests/test_runtime_api.py` checks runtime startup,
shutdown, and the no-auto-configuration mode. These tests do not download
models, access Qdrant, or call Gemini.
