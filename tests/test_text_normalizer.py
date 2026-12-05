
import unittest
import unicodedata

from src.civictrack.ingestion.text_normalizer import (
    normalize_text,
)


class TestTextNormalizer(unittest.TestCase):

    def test_english_text(self):
        text = "  CivicTrack   helps citizens.  "

        result = normalize_text(text)

        self.assertEqual(
            result,
            "CivicTrack helps citizens."
        )

    def test_hindi_text_is_preserved(self):
        text = "यह एक परीक्षण है।"

        result = normalize_text(text)

        self.assertEqual(result, text)

    def test_mixed_language_text(self):
        text = "मुझे   water supply की complaint चाहिए।"

        result = normalize_text(text)

        self.assertEqual(
            result,
            "मुझे water supply की complaint चाहिए।"
        )

    def test_unicode_nfc_normalization(self):
        text = unicodedata.normalize(
            "NFD",
            "हिंदी भाषा"
        )

        result = normalize_text(text)

        self.assertEqual(
            result,
            unicodedata.normalize("NFC", text)
        )

    def test_line_endings(self):
        text = "First line\r\nSecond line\rThird line"

        result = normalize_text(text)

        self.assertEqual(
            result,
            "First line\nSecond line\nThird line"
        )

    def test_paragraphs_are_preserved(self):
        text = (
            "First paragraph.\n\n"
            "Second paragraph."
        )

        result = normalize_text(text)

        self.assertEqual(
            result,
            "First paragraph.\n\nSecond paragraph."
        )

    def test_excessive_blank_lines(self):
        text = "First paragraph.\n\n\n\nSecond paragraph."

        result = normalize_text(text)

        self.assertEqual(
            result,
            "First paragraph.\n\nSecond paragraph."
        )

    def test_invisible_characters_are_removed(self):
        text = "Civic\u200bTrack\u00ad"

        result = normalize_text(text)

        self.assertEqual(result, "CivicTrack")

    def test_non_breaking_spaces(self):
        text = "CivicTrack\u00a0Project"

        result = normalize_text(text)

        self.assertEqual(result, "CivicTrack Project")

    def test_empty_text(self):
        self.assertEqual(normalize_text(""), "")

    def test_whitespace_text(self):
        self.assertEqual(normalize_text("   \n  "), "")

    def test_non_string_input(self):
        with self.assertRaises(TypeError):
            normalize_text(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
