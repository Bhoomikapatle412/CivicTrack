
import unittest

from src.civictrack.ingestion.language_detector import (
    detect_language,
)


class TestLanguageDetector(unittest.TestCase):

    def test_hindi_detection(self):
        result = detect_language("यह एक परीक्षण है")

        self.assertEqual(result["language"], "hi")
        self.assertGreater(result["confidence"], 0)

    def test_english_detection(self):
        result = detect_language(
            "This is a test sentence written in English."
        )

        self.assertEqual(result["language"], "en")
        self.assertGreater(result["confidence"], 0)

    def test_mixed_language_detection(self):
        result = detect_language(
            "मुझे water supply की complaint register करनी है"
        )

        self.assertEqual(result["language"], "mixed")

    def test_empty_text(self):
        result = detect_language("")

        self.assertEqual(result["language"], "unknown")
        self.assertEqual(result["confidence"], 0.0)

    def test_whitespace_text(self):
        result = detect_language("   \n\t  ")

        self.assertEqual(result["language"], "unknown")

    def test_unsupported_language(self):
        result = detect_language(
            "これは日本語で書かれた文章です"
        )

        self.assertEqual(result["language"], "unknown")

    def test_non_string_input(self):
        with self.assertRaises(TypeError):
            detect_language(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
