import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.civictrack.api.runtime import (
    RuntimeConfig,
    RuntimeConfigurationError,
    RuntimeResources,
    _verify_vector_index,
    build_runtime,
    load_processed_artifact,
)


class TestRuntimeConfig(unittest.TestCase):
    def test_default_values_are_for_the_nidaan_pilot(self):
        with patch.dict("os.environ", {}, clear=True):
            config = RuntimeConfig.from_environment()

        self.assertEqual(config.document_id, "nidaan-citizen-manual-en")
        self.assertEqual(config.processed_root, Path("data/processed"))
        self.assertEqual(config.qdrant_path, Path("data/vector_db"))
        self.assertEqual(config.collection_name, "civictrack_documents")
        self.assertEqual(config.top_k, 5)
        self.assertEqual(config.candidate_limit, 20)

    def test_environment_overrides_paths_and_models(self):
        values = {
            "CIVICTRACK_DOCUMENT_ID": "pilot-manual",
            "CIVICTRACK_PROCESSED_ROOT": "tmp/processed",
            "CIVICTRACK_QDRANT_PATH": "tmp/qdrant",
            "CIVICTRACK_QDRANT_COLLECTION": "pilot_collection",
            "CIVICTRACK_EMBEDDING_MODEL": "embedding-test",
            "CIVICTRACK_GEMINI_MODEL": "gemini-test",
        }
        with patch.dict("os.environ", values, clear=True):
            config = RuntimeConfig.from_environment()

        self.assertEqual(config.document_id, "pilot-manual")
        self.assertEqual(config.processed_root, Path("tmp/processed"))
        self.assertEqual(config.qdrant_path, Path("tmp/qdrant"))
        self.assertEqual(config.collection_name, "pilot_collection")
        self.assertEqual(config.embedding_model, "embedding-test")
        self.assertEqual(config.gemini_model, "gemini-test")

    def test_invalid_document_id_is_rejected(self):
        with patch.dict(
            "os.environ",
            {"CIVICTRACK_DOCUMENT_ID": "../outside"},
            clear=True,
        ):
            with self.assertRaises(RuntimeConfigurationError):
                RuntimeConfig.from_environment()

    def test_empty_required_path_is_rejected(self):
        with patch.dict(
            "os.environ",
            {"CIVICTRACK_QDRANT_PATH": " "},
            clear=True,
        ):
            with self.assertRaises(RuntimeConfigurationError):
                RuntimeConfig.from_environment()


class TestProcessedArtifactLoading(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.document_id = "pilot-manual"
        self.source_hash = "a" * 64
        self.directory = self.root / self.document_id
        self.directory.mkdir(parents=True)

        self.artifact = {
            "schema_version": 1,
            "document": {
                "document_id": self.document_id,
                "source_sha256": self.source_hash,
                "title": "Pilot manual",
            },
            "chunks": [
                {
                    "chunk_id": "00000000-0000-0000-0000-000000000001",
                    "document_id": self.document_id,
                    "chunk_index": 0,
                    "text": "A test public-service passage.",
                    "language": "en",
                    "page_numbers": [1],
                    "section": "Introduction",
                }
            ],
        }
        self.artifact_path = self.directory / f"{self.source_hash}.json"
        self.artifact_path.write_text(
            json.dumps(self.artifact),
            encoding="utf-8",
        )
        self.config = RuntimeConfig(
            document_id=self.document_id,
            processed_root=self.root,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_single_valid_artifact(self):
        loaded = load_processed_artifact(self.config)
        self.assertEqual(loaded["document"]["document_id"], self.document_id)
        self.assertEqual(len(loaded["chunks"]), 1)

    def test_missing_artifact_is_rejected(self):
        self.artifact_path.unlink()
        with self.assertRaises(RuntimeConfigurationError):
            load_processed_artifact(self.config)

    def test_multiple_artifact_versions_are_rejected(self):
        second_hash = "b" * 64
        (self.directory / f"{second_hash}.json").write_text(
            json.dumps(self.artifact),
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeConfigurationError):
            load_processed_artifact(self.config)

    def test_invalid_artifact_filename_hash_is_rejected(self):
        self.artifact_path.rename(self.directory / "not-a-hash.json")
        with self.assertRaises(RuntimeConfigurationError):
            load_processed_artifact(self.config)

    def test_document_hash_mismatch_is_rejected(self):
        self.artifact["document"]["source_sha256"] = "b" * 64
        self.artifact_path.write_text(
            json.dumps(self.artifact),
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeConfigurationError):
            load_processed_artifact(self.config)

    def test_empty_chunks_are_rejected(self):
        self.artifact["chunks"] = []
        self.artifact_path.write_text(
            json.dumps(self.artifact),
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeConfigurationError):
            load_processed_artifact(self.config)


class TestVectorIndexVerification(unittest.TestCase):
    def setUp(self):
        self.store = MagicMock()
        self.store.collection_name = "civictrack_documents"
        self.store.client.collection_exists.return_value = True
        self.document = {
            "document_id": "pilot-manual",
            "source_sha256": "a" * 64,
        }

    def test_matching_vector_index_is_accepted(self):
        self.store.client.count.return_value.count = 10

        _verify_vector_index(self.store, self.document)

        self.store.client.count.assert_called_once()
        call_kwargs = self.store.client.count.call_args.kwargs
        self.assertEqual(call_kwargs["collection_name"], "civictrack_documents")
        self.assertTrue(call_kwargs["exact"])

    def test_missing_collection_is_rejected(self):
        self.store.client.collection_exists.return_value = False

        with self.assertRaises(RuntimeConfigurationError):
            _verify_vector_index(self.store, self.document)

    def test_no_matching_document_version_is_rejected(self):
        self.store.client.count.return_value.count = 0

        with self.assertRaises(RuntimeConfigurationError):
            _verify_vector_index(self.store, self.document)

    def test_count_failure_is_wrapped(self):
        self.store.client.count.side_effect = RuntimeError("database error")

        with self.assertRaises(RuntimeConfigurationError):
            _verify_vector_index(self.store, self.document)


class TestBuildRuntime(unittest.TestCase):
    @patch("src.civictrack.api.runtime.GroundedAnswerGenerator")
    @patch("src.civictrack.api.runtime.CivicTrackQAService")
    @patch("src.civictrack.api.runtime.HybridRetriever")
    @patch("src.civictrack.api.runtime.BM25Retriever")
    @patch("src.civictrack.api.runtime.GeminiProvider")
    @patch("src.civictrack.api.runtime.EmbeddingService")
    @patch("src.civictrack.api.runtime.QdrantVectorStore")
    @patch("src.civictrack.api.runtime._verify_vector_index")
    @patch("src.civictrack.api.runtime.load_processed_artifact")
    def test_builds_full_stack_with_injected_components(
        self,
        load_artifact,
        verify_index,
        vector_store_class,
        embedding_class,
        gemini_class,
        bm25_class,
        hybrid_class,
        qa_class,
        answer_class,
    ):
        document = {
            "document_id": "pilot-manual",
            "source_sha256": "a" * 64,
            "title": "Pilot Manual",
        }
        chunks = [{"chunk_id": "chunk-1", "text": "A passage."}]
        load_artifact.return_value = {
            "document": document,
            "chunks": chunks,
        }

        config = RuntimeConfig(document_id="pilot-manual")
        runtime = build_runtime(config)

        self.assertIs(runtime.qa_service, qa_class.return_value)
        self.assertIs(runtime.vector_store, vector_store_class.return_value)
        self.assertIs(runtime.gemini_provider, gemini_class.return_value)

        verify_index.assert_called_once_with(
            vector_store_class.return_value,
            document,
        )
        embedding_class.assert_called_once_with(
            model_name=config.embedding_model,
        )
        bm25_class.assert_called_once_with(
            chunks,
            document_metadata=document,
        )
        hybrid_class.assert_called_once()
        answer_class.assert_called_once_with(gemini_class.return_value)
        qa_class.assert_called_once_with(
            retriever=hybrid_class.return_value,
            answer_generator=answer_class.return_value,
            top_k=config.top_k,
            candidate_limit=config.candidate_limit,
        )

    @patch("src.civictrack.api.runtime.QdrantVectorStore")
    @patch("src.civictrack.api.runtime.load_processed_artifact")
    def test_qdrant_store_is_closed_when_setup_fails(
        self,
        load_artifact,
        vector_store_class,
    ):
        load_artifact.side_effect = RuntimeConfigurationError("missing artifact")

        with self.assertRaises(RuntimeConfigurationError):
            build_runtime(RuntimeConfig())

        vector_store_class.assert_not_called()

    @patch("src.civictrack.api.runtime.GroundedAnswerGenerator")
    @patch("src.civictrack.api.runtime.CivicTrackQAService")
    @patch("src.civictrack.api.runtime.HybridRetriever")
    @patch("src.civictrack.api.runtime.BM25Retriever")
    @patch("src.civictrack.api.runtime.GeminiProvider")
    @patch("src.civictrack.api.runtime.EmbeddingService")
    @patch("src.civictrack.api.runtime.QdrantVectorStore")
    @patch("src.civictrack.api.runtime._verify_vector_index")
    @patch("src.civictrack.api.runtime.load_processed_artifact")
    def test_qdrant_is_closed_when_later_setup_fails(
        self,
        load_artifact,
        verify_index,
        vector_store_class,
        embedding_class,
        gemini_class,
        bm25_class,
        hybrid_class,
        answer_class,
        qa_class,
    ):
        load_artifact.return_value = {
            "document": {
                "document_id": "pilot-manual",
                "source_sha256": "a" * 64,
            },
            "chunks": [{"chunk_id": "chunk-1", "text": "Passage"}],
        }
        embedding_class.side_effect = RuntimeError("model failed")

        with self.assertRaises(RuntimeError):
            build_runtime(RuntimeConfig(document_id="pilot-manual"))

        vector_store_class.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
