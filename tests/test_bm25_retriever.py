import unittest

from src.civictrack.retrieval.bm25 import BM25Retriever


class TestBM25Retriever(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": "chunk-1",
                "document_id": "manual",
                "chunk_index": 0,
                "language": "en",
                "section": "Water Supply",
                "page_numbers": [9],
                "text": "Water supply complaint details and service selection.",
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "manual",
                "chunk_index": 1,
                "language": "hi",
                "section": "Guest Tracking",
                "page_numbers": [11, 12],
                "text": "अतिथि उपयोगकर्ता शिकायत की स्थिति मोबाइल नंबर से देख सकता है।",
            },
            {
                "chunk_id": "chunk-3",
                "document_id": "another",
                "chunk_index": 0,
                "language": "en",
                "section": "Registration",
                "page_numbers": [5],
                "text": "Register with your mobile number and OTP.",
            },
        ]
        self.retriever = BM25Retriever(self.chunks)

    def test_tokenizer_preserves_hindi_words_and_combining_marks(self):
        tokens = BM25Retriever.tokenize("पानी Water Supply शिकायत")
        self.assertIn("पानी", tokens)
        self.assertIn("water", tokens)
        self.assertIn("शिकायत", tokens)

    def test_english_search_returns_matching_chunk(self):
        results = self.retriever.search("water supply complaint")

        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "chunk-1")
        self.assertEqual(results[0]["retrieval_source"], "bm25")

    def test_hindi_search_returns_matching_chunk(self):
        results = self.retriever.search("मोबाइल नंबर से शिकायत की स्थिति")

        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "chunk-2")

    def test_search_can_filter_by_document(self):
        results = self.retriever.search(
            "mobile number OTP",
            document_id="another",
        )
        self.assertEqual([item["chunk_id"] for item in results], ["chunk-3"])

    def test_search_can_filter_by_language(self):
        results = self.retriever.search(
            "शिकायत मोबाइल नंबर",
            language="en",
        )
        self.assertEqual(results, [])

    def test_bm25_results_keep_source_metadata(self):
        retriever = BM25Retriever(
            self.chunks,
            document_metadata={
                "document_id": "manual",
                "source_sha256": "f" * 64,
                "title": "NIDAAN Citizen Manual",
                "file_name": "manual.pdf",
            },
        )
        results = retriever.search("water supply complaint", document_id="manual")

        self.assertEqual(results[0]["source_sha256"], "f" * 64)
        self.assertEqual(results[0]["document_title"], "NIDAAN Citizen Manual")
        self.assertEqual(results[0]["source_file_name"], "manual.pdf")

    def test_non_matching_query_returns_no_results(self):
        self.assertEqual(
            self.retriever.search("property tax"),
            [],
        )

    def test_empty_query_returns_no_results(self):
        self.assertEqual(self.retriever.search("   "), [])

    def test_invalid_query_and_limit_are_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.search(None)
        with self.assertRaises(ValueError):
            self.retriever.search("complaint", limit=0)

    def test_duplicate_chunk_ids_are_rejected(self):
        duplicated = [self.chunks[0], dict(self.chunks[0])]
        with self.assertRaises(ValueError):
            BM25Retriever(duplicated)


if __name__ == "__main__":
    unittest.main(verbosity=2)
