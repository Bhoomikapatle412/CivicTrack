# Processed Document Storage

## Purpose

This stage adds local persistence for outputs produced by the existing PDF ingestion pipeline. It is an intermediate artifact store, not a replacement for the planned PostgreSQL document registry or Qdrant vector database.

## Layout

```text
data/
└── processed/
    └── <document_id>/
        └── <source_sha256>.json
```

The directory is ignored by Git. Raw source PDFs remain under `data/raw/` and are also ignored.

## Artifact identity and repeatability

- The source PDF is fingerprinted using SHA-256, streamed in 1 MiB blocks.
- The artifact path is deterministic for a document ID and source hash.
- Persisted chunk IDs are UUIDv5 values derived from a fixed namespace, source hash, document ID, chunk index, and chunk text.
- Reprocessing identical source content for the same document ID produces the same artifact path and persisted chunk IDs.
- A changed source file produces a new artifact version; prior artifacts are retained.

The existing chunker continues to produce UUIDv4 IDs. The storage boundary assigns stable IDs to persisted copies so the current ingestion API remains backward-compatible.

## Write safety

Artifacts are serialized as UTF-8 JSON and written to a temporary file in the destination directory. The temporary file is flushed and synchronized before `os.replace` atomically promotes it to the final path.

## API

- `DocumentStorage.calculate_file_hash(path)`: calculate a source SHA-256.
- `DocumentStorage.save(ingestion_result, source_path)`: validate and persist an ingestion result.
- `DocumentStorage.load(document_id, source_hash)`: load and validate the stored artifact identity.

## Scope and next step

This stage does not generate embeddings, connect to Qdrant, or create PostgreSQL tables. The next RAG milestone is to select and evaluate a multilingual embedding model, then index persisted chunks in a local/development Qdrant collection while preserving source and page metadata.
