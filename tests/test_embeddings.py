import unittest

from src.civictrack.embeddings.service import (
    EmbeddingError,
    EmbeddingService,
)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False):
        token_count = len(text.split()) + (2 if add_special_tokens else 0)
        return {"input_ids": list(range(token_count))}


class FakeModel:
    max_seq_length = 512

    def __init__(self, dimension=384):
        self.tokenizer = FakeTokenizer()
        self.dimension = dimension
        self.encoded_texts = []

    def encode(self, texts, **kwargs):
        self.encoded_texts = list(texts)
        return [
            [1.0] + [0.0] * (self.dimension - 1)
            for _ in texts
        ]


class TestEmbeddingService(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.service = EmbeddingService(model=self.model)

    def test_passages_receive_passage_prefix(self):
        vectors = self.service.embed_passages(["नगर निगम की जानकारी"])

        self.assertTrue(self.model.encoded_texts[0].startswith("passage: "))
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 384)

    def test_queries_receive_query_prefix(self):
        self.service.embed_queries(["पानी की शिकायत कैसे दर्ज करें?"])

        self.assertTrue(self.model.encoded_texts[0].startswith("query: "))

    def test_batch_encoding_preserves_input_order_and_count(self):
        vectors = self.service.embed_passages(["First passage", "Second passage"])

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(self.model.encoded_texts), 2)

    def test_empty_batch_returns_empty_list(self):
        self.assertEqual(self.service.embed_passages([]), [])

    def test_non_sequence_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.service.embed_passages("not a batch")

    def test_non_string_text_is_rejected(self):
        with self.assertRaises(TypeError):
            self.service.embed_passages(["valid", 123])

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.embed_passages(["   "])

    def test_inputs_over_model_token_limit_are_rejected(self):
        model = FakeModel()
        model.max_seq_length = 4
        service = EmbeddingService(model=model)

        with self.assertRaises(EmbeddingError):
            service.embed_passages(["this input is too long"])

    def test_wrong_embedding_dimension_is_rejected(self):
        model = FakeModel(dimension=8)
        service = EmbeddingService(model=model)

        with self.assertRaises(EmbeddingError):
            service.embed_passages(["a short passage"])

    def test_non_finite_embedding_values_are_rejected(self):
        model = FakeModel()

        def invalid_encode(texts, **kwargs):
            return [[float("nan")] + [0.0] * 383 for _ in texts]

        model.encode = invalid_encode
        with self.assertRaises(EmbeddingError):
            EmbeddingService(model=model).embed_passages(["test"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
