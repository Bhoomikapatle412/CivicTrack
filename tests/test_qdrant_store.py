import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from src.civictrack.vectorstore.qdrant_store import (
    QdrantVectorStore,
    VectorStoreError,
)


class TestQdrantVectorStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.store = QdrantVectorStore(
            path=self.root / "qdrant",
            collection_name="test_documents",
            vector_size=4,
        )
        self.document = {
            "document_id": "test-manual",
            "source_sha256": "a" * 64,
            "title": "Test Manual",
            "file_name": "test.pdf",
            "source_url": "https://example.gov.in/manual.pdf",
        }
        self.chunks = [
            {
                "chunk_id": str(uuid4()),
                "document_id": "test-manual",
                "chunk_index": 0,
                "section": "Water Supply",
                "page_numbers": [2, 3],
                "language": "en",
                "text": "Water supply complaints can be registered.",
                "token_count": 8,
            },
            {
                "chunk_id": str(uuid4()),
                "document_id": "test-manual",
                "chunk_index": 1,
                "section": "Sanitation",
                "page_numbers": [4],
                "language": "hi",
                "text": "सफाई संबंधी शिकायत दर्ज करें।",
                "token_count": 7,
            },
        ]
        self.vectors = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def test_index_chunks_and_search(self):
        indexed = self.store.index_chunks(
            self.chunks, self.vectors, self.document
        )
        results = self.store.search(self.vectors[0], limit=2)

        self.assertEqual(indexed, 2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["section"], "Water Supply")
        self.assertEqual(results[0]["page_numbers"], [2, 3])
        self.assertEqual(results[0]["source_sha256"], "a" * 64)

    def test_search_can_filter_by_document_and_language(self):
        self.store.index_chunks(self.chunks, self.vectors, self.document)

        results = self.store.search(
            self.vectors[0],
            limit=5,
            document_id="test-manual",
            language="hi",
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["language"], "hi")

    def test_reindexing_same_chunk_is_idempotent(self):
        self.store.index_chunks(self.chunks, self.vectors, self.document)
        self.store.index_chunks(self.chunks, self.vectors, self.document)

        count = self.store.client.count(
            collection_name="test_documents",
            exact=True,
        ).count

        self.assertEqual(count, 2)

    def test_persistent_local_store_survives_reopen(self):
        self.store.index_chunks(self.chunks, self.vectors, self.document)
        self.store.close()

        reopened = QdrantVectorStore(
            path=self.root / "qdrant",
            collection_name="test_documents",
            vector_size=4,
        )
        try:
            results = reopened.search(self.vectors[0], limit=1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["document_id"], "test-manual")
        finally:
            reopened.close()
            self.store = QdrantVectorStore(
                path=self.root / "qdrant",
                collection_name="test_documents",
                vector_size=4,
            )

    def test_mismatched_vector_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.index_chunks(
                self.chunks, self.vectors[:1], self.document
            )

    def test_wrong_vector_dimensions_are_rejected(self):
        with self.assertRaises(VectorStoreError):
            self.store.index_chunks(
                self.chunks,
                [[1.0, 0.0], self.vectors[1]],
                self.document,
            )

    def test_non_finite_vector_values_are_rejected(self):
        with self.assertRaises(VectorStoreError):
            self.store.index_chunks(
                self.chunks,
                [[float("nan"), 0.0, 0.0, 0.0], self.vectors[1]],
                self.document,
            )

    def test_chunk_with_invalid_uuid_is_rejected(self):
        invalid = [dict(chunk) for chunk in self.chunks]
        invalid[0]["chunk_id"] = "not-a-uuid"

        with self.assertRaises(ValueError):
            self.store.index_chunks(invalid, self.vectors, self.document)

    def test_chunk_document_mismatch_is_rejected(self):
        invalid = [dict(chunk) for chunk in self.chunks]
        invalid[0]["document_id"] = "another-document"

        with self.assertRaises(ValueError):
            self.store.index_chunks(invalid, self.vectors, self.document)

    def test_invalid_search_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.search(self.vectors[0], limit=0)

    def test_wrong_query_vector_dimension_is_rejected(self):
        with self.assertRaises(VectorStoreError):
            self.store.search([1.0, 0.0], limit=2)

    def test_search_of_missing_collection_returns_empty_list(self):
        self.assertEqual(
            self.store.search(self.vectors[0], limit=3),
            [],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
