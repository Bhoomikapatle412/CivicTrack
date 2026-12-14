import unittest

from src.civictrack.retrieval.evaluation import (
    aggregate_metrics,
    calculate_metrics,
)


class TestRetrievalEvaluation(unittest.TestCase):
    def test_calculates_precision_recall_and_mrr(self):
        results = [
            {"page_numbers": [1]},
            {"page_numbers": [4, 5]},
            {"page_numbers": [8]},
        ]
        metrics = calculate_metrics(results, [4, 5, 8], k=3)

        self.assertAlmostEqual(metrics["precision@3"], 2 / 3)
        self.assertAlmostEqual(metrics["recall@3"], 1.0)
        self.assertAlmostEqual(metrics["mrr@3"], 0.5)

    def test_no_relevant_results_returns_zero_metrics(self):
        metrics = calculate_metrics(
            [{"page_numbers": [1]}],
            [4],
            k=5,
        )
        self.assertEqual(metrics["precision@5"], 0.0)
        self.assertEqual(metrics["recall@5"], 0.0)
        self.assertEqual(metrics["mrr@5"], 0.0)

    def test_invalid_gold_pages_and_k_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_metrics([], [], k=5)
        with self.assertRaises(ValueError):
            calculate_metrics([], [1], k=0)

    def test_aggregates_macro_metrics(self):
        rows = [
            {"precision@5": 0.2, "recall@5": 0.5, "mrr@5": 1.0},
            {"precision@5": 0.4, "recall@5": 1.0, "mrr@5": 0.5},
        ]
        result = aggregate_metrics(rows)
        self.assertAlmostEqual(result["precision@5"], 0.3)
        self.assertAlmostEqual(result["recall@5"], 0.75)
        self.assertAlmostEqual(result["mrr@5"], 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
