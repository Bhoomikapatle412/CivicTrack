import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.civictrack.ingestion.storage import (
    DocumentStorage,
    DocumentStorageError,
)


class TestDocumentStorage(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.source = self.root / "source.pdf"
        self.source.write_bytes(b"%PDF-1.7\nCivicTrack test source\n")
        self.storage = DocumentStorage(self.root / "processed")

        self.result = {
            "document": {
                "document_id": "test-manual",
                "file_name": "source.pdf",
                "title": "Test Manual",
            },
            "extraction_statistics": {"total_pages": 1},
            "normalization_statistics": {"total_pages": 1},
            "chunk_statistics": {"total_chunks": 1},
            "pages": [
                {
                    "page_number": 1,
                    "text": "Original text",
                    "normalized_text": "Original text",
                    "language": "en",
                }
            ],
            "chunks": [
                {
                    "chunk_id": "random-upstream-id",
                    "document_id": "test-manual",
                    "chunk_index": 0,
                    "section": "1. INTRODUCTION",
                    "page_numbers": [1],
                    "language": "en",
                    "text": "A test chunk.",
                    "token_count": 4,
                    "metadata": {},
                }
            ],
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_and_load_round_trip(self):
        saved = self.storage.save(self.result, self.source)
        loaded = self.storage.load(
            "test-manual", saved["source_sha256"]
        )

        self.assertEqual(loaded["document"]["document_id"], "test-manual")
        self.assertEqual(loaded["pages"], self.result["pages"])
        self.assertEqual(loaded["chunks"][0]["text"], "A test chunk.")
        self.assertEqual(loaded["document"]["source_sha256"], hashlib.sha256(
            self.source.read_bytes()
        ).hexdigest())

    def test_chunk_ids_are_stable_across_repeated_saves(self):
        first = self.storage.save(self.result, self.source)
        second = self.storage.save(self.result, self.source)

        self.assertEqual(first["chunk_ids"], second["chunk_ids"])
        self.assertNotEqual(
            first["chunk_ids"][0],
            self.result["chunks"][0]["chunk_id"],
        )

    def test_same_source_and_document_id_use_same_artifact_path(self):
        first = self.storage.save(self.result, self.source)
        second = self.storage.save(self.result, self.source)

        self.assertEqual(first["artifact_path"], second["artifact_path"])
        self.assertTrue(Path(first["artifact_path"]).is_file())

    def test_changed_source_creates_new_artifact_version(self):
        first = self.storage.save(self.result, self.source)
        self.source.write_bytes(self.source.read_bytes() + b"updated")
        second = self.storage.save(self.result, self.source)

        self.assertNotEqual(first["source_sha256"], second["source_sha256"])
        self.assertNotEqual(first["artifact_path"], second["artifact_path"])
        self.assertTrue(Path(first["artifact_path"]).is_file())
        self.assertTrue(Path(second["artifact_path"]).is_file())

    def test_chunk_id_changes_when_chunk_content_changes(self):
        first = self.storage.save(self.result, self.source)
        modified = json.loads(json.dumps(self.result))
        modified["chunks"][0]["text"] = "A changed chunk."
        second = self.storage.save(modified, self.source)

        self.assertNotEqual(first["chunk_ids"], second["chunk_ids"])

    def test_source_hash_is_streamed_and_correct(self):
        expected = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.assertEqual(
            self.storage.calculate_file_hash(self.source), expected
        )

    def test_missing_source_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.storage.calculate_file_hash(self.root / "missing.pdf")

    def test_directory_source_is_rejected(self):
        with self.assertRaises(ValueError):
            self.storage.calculate_file_hash(self.root)

    def test_invalid_document_id_is_rejected(self):
        invalid = dict(self.result)
        invalid["document"] = {"document_id": "../outside"}
        with self.assertRaises(ValueError):
            self.storage.save(invalid, self.source)

    def test_non_dictionary_result_is_rejected(self):
        with self.assertRaises(TypeError):
            self.storage.save([], self.source)

    def test_chunk_document_id_mismatch_is_rejected(self):
        invalid = json.loads(json.dumps(self.result))
        invalid["chunks"][0]["document_id"] = "another-document"
        with self.assertRaises(ValueError):
            self.storage.save(invalid, self.source)

    def test_non_contiguous_chunk_indexes_are_rejected(self):
        invalid = json.loads(json.dumps(self.result))
        invalid["chunks"][0]["chunk_index"] = 2
        with self.assertRaises(ValueError):
            self.storage.save(invalid, self.source)

    def test_missing_artifact_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            self.storage.load("test-manual", "0" * 64)

    def test_invalid_hash_is_rejected(self):
        with self.assertRaises(ValueError):
            self.storage.load("test-manual", "not-a-hash")

    def test_corrupted_json_raises_storage_error(self):
        saved = self.storage.save(self.result, self.source)
        path = Path(saved["artifact_path"])
        path.write_text("{broken", encoding="utf-8")

        with self.assertRaises(DocumentStorageError):
            self.storage.load("test-manual", saved["source_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
