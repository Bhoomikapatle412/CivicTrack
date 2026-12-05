
from collections import Counter

from src.civictrack.ingestion.pdf_extractor import extract_pdf
from src.civictrack.ingestion.text_normalizer import normalize_text
from src.civictrack.ingestion.chunker import DocumentChunker


PDF_PATH = (
    "data/raw/nidaan/"
    "nidaan-citizen-user-manual-en.pdf"
)

DOCUMENT_ID = "SRC-001"


def main():
    print("\n========== PDF EXTRACTION ==========")

    result = extract_pdf(PDF_PATH)

    pages = result["pages"]

    print("Total pages:", len(pages))
    print("Extracted characters:", result["statistics"]["total_characters"])

    print("\n========== TEXT NORMALIZATION ==========")

    for page in pages:
        page["normalized_text"] = normalize_text(
            page["text"]
        )

    print("Normalized pages:", len(pages))

    print("\n========== DOCUMENT CHUNKING ==========")

    chunker = DocumentChunker(
        target_tokens=400,
        max_tokens=500,
        overlap_tokens=60,
        min_tokens=50,
    )

    chunks = chunker.chunk_document(
        pages=pages,
        document_id=DOCUMENT_ID,
    )

    print("Total chunks:", len(chunks))

    if not chunks:
        print("No chunks generated.")
        return

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    print("Minimum chunk tokens:", min(token_counts))
    print("Maximum chunk tokens:", max(token_counts))
    print("Average chunk tokens:", round(
        sum(token_counts) / len(token_counts), 2
    ))

    print("\n========== LANGUAGE DISTRIBUTION ==========")

    language_counts = Counter(
        chunk["language"]
        for chunk in chunks
    )

    for language, count in language_counts.items():
        print(f"{language}: {count}")

    print("\n========== SECTION DISTRIBUTION ==========")

    section_counts = Counter(
        chunk["section"]
        for chunk in chunks
    )

    for section, count in section_counts.items():
        print(f"{section}: {count} chunks")

    print("\n========== CHUNK PREVIEWS ==========")

    for chunk in chunks:
        print("\n" + "=" * 65)
        print("Chunk ID:", chunk["chunk_id"])
        print("Chunk index:", chunk["chunk_index"])
        print("Section:", chunk["section"])
        print("Pages:", chunk["page_numbers"])
        print("Language:", chunk["language"])
        print("Tokens:", chunk["token_count"])
        print("Text preview:")
        print(chunk["text"][:700])

    print("\n========== VALIDATION ==========")

    assert all(
        chunk["token_count"] <= chunker.max_tokens
        for chunk in chunks
    ), "A chunk exceeds the maximum token limit."

    assert all(
        chunk["document_id"] == DOCUMENT_ID
        for chunk in chunks
    ), "Document ID mismatch."

    print("All chunks satisfy the maximum token limit.")
    print("Document ID preserved in all chunks.")


if __name__ == "__main__":
    main()
