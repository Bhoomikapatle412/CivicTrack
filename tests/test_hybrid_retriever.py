import unittest

from src.civictrack.retrieval.hybrid import HybridRetriever


class FakeEmbeddingService:
    def embed_queries(self, queries):
        self.queries = list(queries)
        return [[0.1, 0.2, 0.3]]


class FakeVectorStore:
    def search(self, vector, **kwargs):
        self.vector = vector
        return [
            {
                "chunk_id": "a",
                "point_id": "a",
                "document_id": "manual",
                "chunk_index": 0,
                "text": "water and sanitation",
                "page_numbers": [9],
                "language": "en",
                "score": 0.9,
            },
            {
                "chunk_id": "b",
                "point_id": "b",
                "document_id": "manual",
                "chunk_index": 1,
                "text": "guest tracking with docket number",
                "page_numbers": [11],
                "language": "en",
                "score": 0.8,
            },
        ]


class FakeReranker:
    def rerank(self, query, candidates, limit=5):
        ordered = list(reversed(candidates))
        return ordered[:limit]


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        chunks = [
            {
                "chunk_id": "a",
                "document_id": "manual",
                "chunk_index": 0,
                "text": "water supply complaint details",
                "page_numbers": [9],
                "language": "en",
            },
            {
                "chunk_id": "b",
                "document_id": "manual",
                "chunk_index": 1,
                "text": "guest tracking docket number",
                "page_numbers": [11],
                "language": "en",
            },
        ]
        self.embedder = FakeEmbeddingService()
        self.vector_store = FakeVectorStore()
        self.retriever = HybridRetriever(
            chunks,
            self.embedder,
            self.vector_store,
        )

    def test_retrieve_candidates_combines_vector_and_bm25(self):
        rankings = self.retriever.retrieve_candidates(
            "water supply complaint",
            candidate_limit=5,
        )

        self.assertEqual(len(rankings["vector"]), 2)
        self.assertTrue(rankings["bm25"])
        self.assertTrue(rankings["hybrid"])
        shared = next(
            item for item in rankings["hybrid"]
            if item["chunk_id"] == "a"
        )
        self.assertEqual(
            set(shared["retrieval_sources"]),
            {"vector", "bm25"},
        )

    def test_query_embedding_is_generated_and_forwarded(self):
        self.retriever.retrieve_candidates("water supply complaint")

        self.assertEqual(
            self.embedder.queries,
            ["water supply complaint"],
        )
        self.assertEqual(
            self.vector_store.vector,
            [0.1, 0.2, 0.3],
        )

    def test_optional_reranker_is_applied(self):
        results = self.retriever.search(
            "water supply complaint",
            limit=2,
            reranker=FakeReranker(),
        )
        self.assertEqual(len(results), 2)

    def test_non_empty_query_and_positive_limits_are_required(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve_candidates(" ")
        with self.assertRaises(ValueError):
            self.retriever.search("query", limit=0)
        with self.assertRaises(ValueError):
            self.retriever.retrieve_candidates("query", candidate_limit=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
