
"""
CivicTrack Structure-Aware Chunking Module.

Preserves document headings, paragraphs, page references,
language metadata, and controlled token overlap.
"""

import re
import uuid
from typing import Any

import tiktoken


class ChunkingError(Exception):
    """Raised when document chunking fails."""


class DocumentChunker:

    DOCUMENT_HEADERS = {
        "nidaan 1100",
        "state urban development agency",
        "government of chhattisgarh",
    }

    def __init__(
        self,
        target_tokens: int = 400,
        max_tokens: int = 500,
        overlap_tokens: int = 60,
        min_tokens: int = 50,
        encoding_name: str = "cl100k_base",
    ):
        if target_tokens <= 0 or max_tokens <= 0:
            raise ValueError("Token limits must be positive.")

        if target_tokens > max_tokens:
            raise ValueError(
                "Target tokens cannot exceed maximum tokens."
            )

        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("Invalid overlap token count.")

        if min_tokens <= 0 or min_tokens > max_tokens:
            raise ValueError("Invalid minimum token count.")

        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens

        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:
            raise ValueError(
                f"Unable to load tokenizer: {encoding_name}"
            ) from exc

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    @classmethod
    def _is_heading(cls, line: str) -> bool:
        """Identify genuine headings, not bullets or figure captions."""

        line = line.strip()

        if not line or len(line) > 100:
            return False

        # Bullet points must remain part of the surrounding content.
        if re.match(r"^[•●▪◦‣*-]\s*", line):
            return False

        normalized = re.sub(r"\s+", " ", line).strip().lower()

        if normalized in cls.DOCUMENT_HEADERS:
            return False

        # Figure captions are not section headings.
        if re.match(
            r"^(?:figure|fig)\b",
            line,
            re.IGNORECASE,
        ):
            return False

        # Numbered headings, including Hindi headings.
        if re.match(
            r"^\d+(?:\.\d+)*\.?\s+\S",
            line,
        ):
            return True

        # Short uppercase headings.
        if (
            line.isupper()
            and any(char.isalpha() for char in line)
            and len(line.split()) <= 12
        ):
            return True

        # Title-style headings: Latin-script text only.
        if not re.search(r"[A-Za-z]", line):
            return False

        if re.search(r"[.!?।]$", line):
            return False

        if len(line.split()) < 2 or len(line.split()) > 8:
            return False

        if line.endswith(":"):
            return False

        words = line.split()

        capitalized_words = sum(
            1 for word in words
            if word[:1].isupper()
        )

        return (
            capitalized_words >= 2
            and capitalized_words / len(words) >= 0.6
        )

    @staticmethod
    def _is_table_of_contents_page(text: str) -> bool:
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        has_toc_title = any(
            line.lower().strip(" :") in {
                "table of contents",
                "contents",
            }
            for line in lines
        )

        if not has_toc_title:
            return False

        dotted_entries = sum(
            1 for line in lines
            if re.search(r"\.{2,}\s*\d+\s*$", line)
        )

        numbered_entries = sum(
            1 for line in lines
            if re.match(r"^\d+(?:\.\d+)*\.?\s+\S", line)
        )

        return dotted_entries >= 2 or numbered_entries >= 4

    def _split_long_text(self, text: str) -> list[str]:
        """Split long paragraphs, preferring sentence boundaries."""

        if self.count_tokens(text) <= self.max_tokens:
            return [text]

        sentences = re.split(
            r"(?<=[.!?।])\s+",
            text,
        )

        fragments = []
        current = ""

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            candidate = (
                f"{current} {sentence}".strip()
                if current
                else sentence
            )

            if self.count_tokens(candidate) <= self.max_tokens:
                current = candidate
                continue

            if current:
                fragments.append(current)
                current = ""

            if self.count_tokens(sentence) <= self.max_tokens:
                current = sentence
                continue

            tokens = self.encoding.encode(sentence)

            for start in range(0, len(tokens), self.max_tokens):
                window = tokens[start:start + self.max_tokens]
                fragment = self.encoding.decode(window)

                if self.count_tokens(fragment) > self.max_tokens:
                    raise ChunkingError(
                        "Tokenizer produced an oversized fragment."
                    )

                fragments.append(fragment)

        if current:
            fragments.append(current)

        return fragments

    def _build_sections(
        self,
        pages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Group paragraphs under their detected section headings."""

        sections = []
        current_heading = "General"
        current_items = []

        def flush_section():
            nonlocal current_items

            if current_items:
                sections.append({
                    "section": current_heading,
                    "items": current_items,
                })
                current_items = []

        for page in pages:
            if not isinstance(page, dict):
                raise TypeError("Each page must be a dictionary.")

            if "page_number" not in page:
                raise ValueError(
                    "Each page must contain page_number."
                )

            page_number = page["page_number"]

            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number <= 0
            ):
                raise ValueError(
                    "Page numbers must be positive integers."
                )

            text = page.get(
                "normalized_text",
                page.get("text", ""),
            )

            if not isinstance(text, str):
                raise TypeError("Page text must be a string.")

            if not text.strip():
                continue

            if self._is_table_of_contents_page(text):
                continue

            language = page.get("language", "unknown")

            if not isinstance(language, str):
                language = "unknown"

            paragraph_lines = []

            def flush_paragraph():
                nonlocal paragraph_lines

                paragraph = "\n".join(paragraph_lines).strip()
                paragraph_lines = []

                if paragraph:
                    current_items.append({
                        "text": paragraph,
                        "page_number": page_number,
                        "language": language,
                    })

            for raw_line in text.splitlines():
                line = raw_line.strip()

                if not line:
                    flush_paragraph()
                    continue

                if self._is_heading(line):
                    flush_paragraph()
                    flush_section()
                    current_heading = line
                    continue

                if line.lower() in self.DOCUMENT_HEADERS:
                    continue

                paragraph_lines.append(line)

            flush_paragraph()

        flush_section()
        return sections

    def _get_overlap(
        self,
        previous_item: dict[str, Any] | None,
    ) -> str:
        """Extract overlap from the last source fragment only."""

        if not previous_item or self.overlap_tokens == 0:
            return ""

        tokens = self.encoding.encode(previous_item["text"])

        if not tokens:
            return ""

        size = min(self.overlap_tokens, len(tokens))

        return self.encoding.decode(
            tokens[-size:]
        ).strip()

    def chunk_document(
        self,
        pages: list[dict[str, Any]],
        document_id: str,
    ) -> list[dict[str, Any]]:
        """Convert extracted pages into structure-aware chunks."""

        if not isinstance(pages, list):
            raise TypeError("Pages must be provided as a list.")

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError(
                "Document ID must be a non-empty string."
            )

        try:
            sections = self._build_sections(pages)
            chunks = []

            for section in sections:
                current_text = ""
                current_items = []

                def flush_chunk():
                    nonlocal current_text, current_items

                    text = current_text.strip()

                    if not text:
                        return

                    token_count = self.count_tokens(text)

                    if token_count > self.max_tokens:
                        raise ChunkingError(
                            "Chunk exceeds the maximum token limit."
                        )

                    page_numbers = sorted({
                        item["page_number"]
                        for item in current_items
                    })

                    languages = sorted({
                        item["language"]
                        for item in current_items
                    })

                    chunks.append({
                        "chunk_id": str(uuid.uuid4()),
                        "document_id": document_id,
                        "chunk_index": len(chunks),
                        "section": section["section"],
                        "page_numbers": page_numbers,
                        "language": (
                            languages[0]
                            if len(languages) == 1
                            else "mixed"
                        ),
                        "text": text,
                        "token_count": token_count,
                        "metadata": {},
                    })

                    current_text = ""
                    current_items = []

                for source_item in section["items"]:
                    fragments = self._split_long_text(
                        source_item["text"]
                    )

                    for fragment in fragments:
                        fragment_item = {
                            "text": fragment,
                            "page_number": source_item["page_number"],
                            "language": source_item["language"],
                        }

                        candidate = (
                            f"{current_text}\n\n{fragment}"
                            if current_text
                            else fragment
                        )

                        should_flush = (
                            bool(current_text)
                            and self.count_tokens(candidate)
                            > self.target_tokens
                        )

                        if (
                            should_flush
                            and self.count_tokens(current_text)
                            < self.min_tokens
                            and self.count_tokens(candidate)
                            <= self.max_tokens
                        ):
                            should_flush = False

                        if should_flush:
                            previous_item = (
                                current_items[-1]
                                if current_items
                                else None
                            )

                            flush_chunk()

                            overlap = self._get_overlap(previous_item)

                            if overlap:
                                overlap_text = (
                                    f"{overlap}\n\n{fragment}"
                                )

                                if (
                                    self.count_tokens(overlap_text)
                                    <= self.max_tokens
                                ):
                                    current_text = overlap_text
                                    current_items = [{
                                        "text": overlap,
                                        "page_number": previous_item[
                                            "page_number"
                                        ],
                                        "language": previous_item[
                                            "language"
                                        ],
                                    }]
                                else:
                                    current_text = fragment
                                    current_items = []
                            else:
                                current_text = fragment
                                current_items = []

                        else:
                            current_text = candidate

                        current_items.append(fragment_item)

                        if (
                            self.count_tokens(current_text)
                            > self.max_tokens
                        ):
                            raise ChunkingError(
                                "Unable to enforce maximum chunk size."
                            )

                flush_chunk()

            return chunks

        except ChunkingError:
            raise

        except Exception as exc:
            raise ChunkingError(
                f"Document chunking failed: {exc}"
            ) from exc
