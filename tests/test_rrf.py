import unittest

from src.civictrack.retrieval.rrf import reciprocal_rank_fusion


class TestReciprocalRankFusion(unittest.TestCase):
    def setUp(self):
        self.vector = [
            {"chunk_id": "a", "text": "A", "score": 0.99},
            {"chunk_id": "b", "text": "B", "score": 0.80},
        ]
        self.bm25 = [
            {"chunk_id": "b", "text": "B", "bm25_score": 12.0},
            {"chunk_id": "c", "text": "C", "bm25_score": 8.0},
        ]

    def test_fuses_two_rankings_and_keeps_shared_results_once(self):
        results = reciprocal_rank_fusion(
            {"vector": self.vector, "bm25": self.bm25}
        )

        self.assertEqual({item["chunk_id"] for item in results}, {"a", "b", "c"})
        self.assertEqual(len(results), 3)
        shared = next(item for item in results if item["chunk_id"] == "b")
        self.assertEqual(set(shared["retrieval_sources"]), {"vector", "bm25"})

    def test_shared_high_rank_result_gets_larger_fusion_score(self):
        results = reciprocal_rank_fusion(
            {"vector": self.vector, "bm25": self.bm25}
        )
        scores = {item["chunk_id"]: item["rrf_score"] for item in results}
        self.assertGreater(scores["b"], scores["a"])
        self.assertGreater(scores["b"], scores["c"])

    def test_weights_control_source_contribution(self):
        results = reciprocal_rank_fusion(
            {"vector": self.vector, "bm25": self.bm25},
            weights={"vector": 0.0, "bm25": 1.0},
        )
        self.assertEqual(
            [item["chunk_id"] for item in results],
            ["b", "c", "a"],
        )

    def test_duplicate_within_one_source_counts_once(self):
        rankings = {
            "bm25": [
                {"chunk_id": "a"},
                {"chunk_id": "a"},
            ]
        }
        result = reciprocal_rank_fusion(rankings)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source_ranks"]["bm25"], 1)

    def test_invalid_rank_constant_and_identity_are_rejected(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, rank_constant=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({"bm25": [{"text": "missing id"}]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
