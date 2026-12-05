
"""
CivicTrack Text Normalization Module

Cleans extracted text while preserving its original meaning,
language and paragraph structure.

Designed for English and Hindi civic documents.
"""

import re
import unicodedata


# Characters that should not remain in normalized text.
INVISIBLE_CHARACTERS = (
    "\ufeff",  # Byte Order Mark
    "\u00ad",  # Soft hyphen
    "\u200b",  # Zero-width space
    "\u200c",  # Zero-width non-joiner
    "\u200d",  # Zero-width joiner
)


def normalize_text(text: str) -> str:
    """
    Normalize extracted text without changing its meaning.

    Operations:
    1. Validate input.
    2. Apply Unicode NFC normalization.
    3. Remove selected invisible formatting characters.
    4. Normalize line endings and non-breaking spaces.
    5. Clean horizontal whitespace.
    6. Preserve paragraph boundaries.

    Args:
        text: Original extracted text.

    Returns:
        Normalized text.

    Raises:
        TypeError: If input is not a string.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if not text.strip():
        return ""

    # Normalize Unicode while preserving Hindi characters.
    normalized = unicodedata.normalize("NFC", text)

    # Remove unwanted invisible formatting characters.
    for character in INVISIBLE_CHARACTERS:
        normalized = normalized.replace(character, "")

    # Standardize line endings.
    normalized = normalized.replace("\r\n", "\n")
    normalized = normalized.replace("\r", "\n")

    # Replace non-breaking spaces with ordinary spaces.
    normalized = normalized.replace("\u00a0", " ")

    # Process individual lines.
    lines = []

    for line in normalized.split("\n"):
        # Collapse repeated horizontal whitespace.
        cleaned_line = re.sub(r"[^\S\n]+", " ", line)

        # Remove unnecessary spaces around line content.
        cleaned_line = cleaned_line.strip()

        lines.append(cleaned_line)

    # Preserve paragraph boundaries while removing
    # excessive consecutive blank lines.
    normalized = "\n".join(lines)

    normalized = re.sub(r"\n{3,}", "\n\n", normalized)

    return normalized.strip()
