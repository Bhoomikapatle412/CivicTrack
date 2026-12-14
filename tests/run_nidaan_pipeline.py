from pathlib import Path

from src.civictrack.ingestion.pipeline import ingest_pdf
from src.civictrack.ingestion.storage import DocumentStorage


def main():
    pdf_path = Path(
        "data/raw/nidaan/nidaan-citizen-user-manual-en.pdf"
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"NIDAAN manual not found: {pdf_path.resolve()}"
        )

    print("\n========== CIVICTRACK INGESTION PIPELINE ==========")

    result = ingest_pdf(
        pdf_path=pdf_path,
        document_id="nidaan-citizen-manual-en",
    )

    print("\n========== DOCUMENT INFORMATION ==========")

    document = result["document"]

    print(f"Document ID: {document['document_id']}")
    print(f"File name: {document['file_name']}")
    print(f"Title: {document['title']}")

    print("\n========== EXTRACTION STATISTICS ==========")

    for key, value in result["extraction_statistics"].items():
        print(f"{key}: {value}")

    print("\n========== NORMALIZATION STATISTICS ==========")

    for key, value in result["normalization_statistics"].items():
        print(f"{key}: {value}")

    print("\n========== CHUNK STATISTICS ==========")

    for key, value in result["chunk_statistics"].items():
        print(f"{key}: {value}")

    print("\n========== PERSISTING PROCESSED DOCUMENT ==========")

    storage = DocumentStorage()
    saved = storage.save(result, pdf_path)

    print(f"Source SHA-256: {saved['source_sha256']}")
    print(f"Artifact: {saved['artifact_path']}")
    print(f"Stored pages: {saved['page_count']}")
    print(f"Stored chunks: {saved['chunk_count']}")

    loaded = storage.load(
        saved["document_id"],
        saved["source_sha256"],
    )

    assert loaded["document"]["source_sha256"] == saved["source_sha256"]
    assert len(loaded["chunks"]) == saved["chunk_count"]
    assert [
        chunk["chunk_id"] for chunk in loaded["chunks"]
    ] == saved["chunk_ids"]

    print("\nStorage round-trip validation passed.")
    print("\n========== PIPELINE COMPLETED ==========")


if __name__ == "__main__":
    main()
