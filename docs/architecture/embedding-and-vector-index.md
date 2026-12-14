# Embedding Generation and Local Vector Index

## Model decision

Initial model: **intfloat/multilingual-e5-small**

- Sentence Transformers implementation.
- 384-dimensional dense embeddings.
- Multilingual model intended for cross-language retrieval.
- E5 query and passage prefixes are mandatory for retrieval quality.
- Model input limit is 512 tokens; CivicTrack checks the model tokenizer length and rejects oversized inputs rather than silently accepting truncation.

The model is an initial baseline, not a final quality claim. Hindi and English retrieval quality must be measured on a CivicTrack-specific question set before production selection.

## Encoding conventions

- Indexed chunks: passage prefix followed by the chunk text.
- User questions: query prefix followed by the question text.
- Embeddings are L2-normalized.
- The initial implementation runs on CPU to avoid requiring a CUDA setup.

## Local Qdrant

The Qdrant Python client runs in local persistent mode without a separate server.

- Database directory: data/vector_db/
- Collection: civictrack_documents
- Vector size: 384
- Distance: cosine
- Point ID: persisted deterministic UUID chunk ID

The database directory is excluded from Git. Qdrant can later be switched to a server deployment without changing the embedding model interface.

## Payload

Each indexed point carries:
- document ID and persisted chunk ID;
- chunk index and text;
- section heading;
- original page numbers;
- language and token count;
- source SHA-256;
- document title and source filename;
- source URL, authority, and version when those fields are supplied by document metadata.

Local file-system paths are deliberately not copied into vector payloads.

## Idempotency and validation

Upserts use stable persisted chunk UUIDs. Re-indexing a document version updates the same points instead of creating duplicates. Source hash remains in the payload so retrieval results can be tied back to the processed artifact.

## Manual smoke test

After running the document ingestion runner, execute:

python -m tests.run_nidaan_vector_index

The first execution downloads the model. It then embeds the stored NIDAAN chunks, persists them in local Qdrant, and runs one English and one Hindi retrieval query.

## Next step

Build a labelled bilingual retrieval-evaluation set. Measure Recall@K, Precision@K, MRR, and whether retrieved pages support the expected answer. Then add BM25 and hybrid result fusion before connecting Gemini response generation.
