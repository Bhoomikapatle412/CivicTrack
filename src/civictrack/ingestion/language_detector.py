
"""
CivicTrack Language Detection Module

Detects English, Hindi and mixed Hindi-English text.

Original text is never translated or modified.
"""

import re
from typing import Any

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException


# Make language detection reproducible across runs.
DetectorFactory.seed = 0


SUPPORTED_LANGUAGES = {"en", "hi"}

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> dict[str, Any]:
    """
    Detect the language of a text passage.

    Returns:
        {
            "language": "en" | "hi" | "mixed" | "unknown",
            "confidence": float,
            "probabilities": dict
        }

    Mixed detection uses the presence of both Devanagari
    and Latin scripts. Other text uses langdetect.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    cleaned_text = text.strip()

    if not cleaned_text:
        return {
            "language": "unknown",
            "confidence": 0.0,
            "probabilities": {},
        }

    devanagari_count = len(
        DEVANAGARI_PATTERN.findall(cleaned_text)
    )

    latin_count = len(
        LATIN_PATTERN.findall(cleaned_text)
    )

    alphabetic_count = devanagari_count + latin_count

    # Identify text containing meaningful amounts of both scripts.
    if alphabetic_count > 0:
        devanagari_ratio = devanagari_count / alphabetic_count
        latin_ratio = latin_count / alphabetic_count

        if devanagari_ratio >= 0.15 and latin_ratio >= 0.15:
            return {
                "language": "mixed",
                "confidence": round(
                    min(devanagari_ratio, latin_ratio) * 2,
                    4,
                ),
                "probabilities": {},
            }

    try:
        predictions = detect_langs(cleaned_text)

    except LangDetectException:
        return {
            "language": "unknown",
            "confidence": 0.0,
            "probabilities": {},
        }

    probabilities = {
        prediction.lang: round(prediction.prob, 4)
        for prediction in predictions
    }

    best_prediction = predictions[0]
    detected_code = best_prediction.lang
    confidence = round(best_prediction.prob, 4)

    if detected_code not in SUPPORTED_LANGUAGES:
        language = "unknown"
        confidence = 0.0
    else:
        language = detected_code

    return {
        "language": language,
        "confidence": confidence,
        "probabilities": probabilities,
    }
