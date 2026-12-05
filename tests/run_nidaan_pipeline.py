
from pathlib import Path

from src.civictrack.ingestion.pipeline import ingest_pdf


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

    print("\n========== CHUNK DETAILS ==========")

    for chunk in result["chunks"]:
        print("\n" + "=" * 65)
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Chunk Index: {chunk['chunk_index']}")
        print(f"Section: {chunk['section']}")
        print(f"Pages: {chunk['page_numbers']}")
        print(f"Language: {chunk['language']}")
        print(f"Tokens: {chunk['token_count']}")
        print(f"Text Preview:\n{chunk['text'][:500]}")

    print("\n========== VALIDATION ==========")

    chunks = result["chunks"]

    assert len(chunks) > 0, "No chunks were generated."

    assert all(
        chunk["document_id"] == "nidaan-citizen-manual-en"
        for chunk in chunks
    ), "Document ID mismatch."

    assert all(
        chunk["token_count"] <= 500
        for chunk in chunks
    ), "A chunk exceeds the configured maximum token limit."

    assert all(
        "normalized_text" in page
        for page in result["pages"]
    ), "Normalized text missing from a page."

    assert all(
        "text" in page
        for page in result["pages"]
    ), "Original extracted text missing from a page."

    print("All pipeline validations passed.")

    print("\n========== PIPELINE COMPLETED ==========")


if __name__ == "__main__":
    main()
