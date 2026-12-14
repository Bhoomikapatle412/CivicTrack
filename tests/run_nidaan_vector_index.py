import json
from pathlib import Path

from src.civictrack.embeddings.service import EmbeddingService
from src.civictrack.vectorstore.qdrant_store import QdrantVectorStore


DOCUMENT_ID = "nidaan-citizen-manual-en"


def main():
    artifact_directory = Path("data/processed") / DOCUMENT_ID
    artifacts = sorted(artifact_directory.glob("*.json"))

    if not artifacts:
        raise FileNotFoundError(
            "No processed NIDAAN artifact found. Run "
            "'python -m tests.run_nidaan_pipeline' first."
        )
    if len(artifacts) > 1:
        raise RuntimeError(
            "Multiple NIDAAN artifact versions exist. Select the intended "
            "source hash before indexing to avoid indexing an outdated version."
        )

    artifact_path = artifacts[0]
    source_hash = artifact_path.stem

    with artifact_path.open("r", encoding="utf-8") as artifact_file:
        artifact = json.load(artifact_file)

    document = artifact["document"]
    if document.get("document_id") != DOCUMENT_ID:
        raise ValueError("Processed artifact document ID does not match.")
    if document.get("source_sha256") != source_hash:
        raise ValueError("Artifact filename does not match its source hash.")

    chunks = artifact["chunks"]
    if not chunks:
        raise ValueError("The processed artifact contains no chunks.")

    print("\n========== CIVICTRACK EMBEDDING GENERATION ==========")
    print(f"Model: {EmbeddingService.DEFAULT_MODEL}")
    print(f"Document: {DOCUMENT_ID}")
    print(f"Source SHA-256: {source_hash}")
    print(f"Chunks to embed: {len(chunks)}")
    print("The first run downloads the model from Hugging Face.")

    embedder = EmbeddingService()
    vectors = embedder.embed_passages(
        [chunk["text"] for chunk in chunks]
    )

    print(f"Generated embeddings: {len(vectors)}")
    print(f"Vector dimensions: {len(vectors[0])}")

    print("\n========== QDRANT INDEXING ==========")
    store = QdrantVectorStore()
    try:
        indexed = store.index_chunks(
            chunks=chunks,
            vectors=vectors,
            document=document,
        )
        print(f"Collection: {store.collection_name}")
        print(f"Indexed points: {indexed}")
        print(f"Persistent database: {store.path}")

        print("\n========== BILINGUAL RETRIEVAL SMOKE TEST ==========")
        queries = [
            "How can I register a complaint about water supply?",
            "पानी की आपूर्ति से संबंधित शिकायत कैसे दर्ज करें?",
        ]
        query_vectors = embedder.embed_queries(queries)

        for query, query_vector in zip(queries, query_vectors):
            results = store.search(query_vector, limit=3)
            print(f"\nQuery: {query}")
            if not results:
                print("No matching passages found.")
                continue

            for rank, result in enumerate(results, start=1):
                print(
                    f"{rank}. Score: {result['score']:.4f} | "
                    f"Section: {result.get('section')} | "
                    f"Pages: {result.get('page_numbers')}"
                )
                print(result["text"][:260].replace("\n", " "))

    finally:
        store.close()

    print("\n========== VECTOR INDEXING COMPLETED ==========")


if __name__ == "__main__":
    main()
