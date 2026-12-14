import unittest

from src.civictrack.retrieval.reranker import (
    CrossEncoderReranker,
    RerankingError,
)


class FakeTokenizer:
    def __call__(
        self,
        query,
        passage,
        add_special_tokens=True,
        truncation=False,
    ):
        return {"input_ids": list(range(len((query + " " + passage).split()) + 2))}


class FakeCrossEncoder:
    tokenizer = FakeTokenizer()

    def predict(self, pairs, **kwargs):
        return [10.0 if "relevant" in passage else -2.0 for _, passage in pairs]


class TestCrossEncoderReranker(unittest.TestCase):
    def setUp(self):
        self.reranker = CrossEncoderReranker(model=FakeCrossEncoder())
        self.candidates = [
            {"chunk_id": "a", "text": "unrelated passage", "rrf_score": 0.04},
            {"chunk_id": "b", "text": "relevant passage", "rrf_score": 0.03},
        ]

    def test_reranker_reorders_candidates_by_cross_encoder_score(self):
        results = self.reranker.rerank("test query", self.candidates, limit=2)

        self.assertEqual(results[0]["chunk_id"], "b")
        self.assertGreater(
            results[0]["reranker_score"],
            results[1]["reranker_score"],
        )

    def test_reranking_preserves_original_metadata(self):
        results = self.reranker.rerank("test query", self.candidates)

        self.assertIn("rrf_score", results[0])
        self.assertIn("text", results[0])
        self.assertIn("reranker_score", results[0])

    def test_reranker_respects_limit(self):
        results = self.reranker.rerank("test query", self.candidates, limit=1)
        self.assertEqual(len(results), 1)

    def test_empty_candidates_return_empty_list(self):
        self.assertEqual(self.reranker.rerank("test query", []), [])

    def test_oversized_pair_is_rejected(self):
        reranker = CrossEncoderReranker(
            model=FakeCrossEncoder(),
            max_length=3,
        )
        with self.assertRaises(RerankingError):
            reranker.rerank("query", self.candidates)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.reranker.rerank("", self.candidates)
        with self.assertRaises(ValueError):
            self.reranker.rerank("query", self.candidates, limit=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
