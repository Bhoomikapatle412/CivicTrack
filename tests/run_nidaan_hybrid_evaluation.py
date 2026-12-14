import json
from collections import defaultdict
from pathlib import Path

from src.civictrack.embeddings.service import EmbeddingService
from src.civictrack.retrieval.bm25 import BM25Retriever
from src.civictrack.retrieval.evaluation import (
    aggregate_metrics,
    calculate_metrics,
)
from src.civictrack.retrieval.hybrid import HybridRetriever
from src.civictrack.retrieval.reranker import CrossEncoderReranker
from src.civictrack.vectorstore.qdrant_store import QdrantVectorStore


DOCUMENT_ID = "nidaan-citizen-manual-en"
EVALUATION_PATH = Path("tests/fixtures/nidaan_retrieval_eval.json")
TOP_K = 5
CANDIDATE_LIMIT = 20


def load_processed_artifact():
    artifact_directory = Path("data/processed") / DOCUMENT_ID
    artifacts = sorted(artifact_directory.glob("*.json"))

    if not artifacts:
        raise FileNotFoundError(
            "No processed NIDAAN artifact found. Run "
            "'python -m tests.run_nidaan_pipeline' first."
        )
    if len(artifacts) > 1:
        raise RuntimeError(
            "Multiple processed NIDAAN versions exist. Keep one selected "
            "version or extend this runner with an explicit source hash."
        )

    with artifacts[0].open("r", encoding="utf-8") as artifact_file:
        artifact = json.load(artifact_file)

    if artifact.get("document", {}).get("document_id") != DOCUMENT_ID:
        raise ValueError("Processed artifact has an unexpected document ID.")
    if artifact.get("document", {}).get("source_sha256") != artifacts[0].stem:
        raise ValueError("Artifact filename and source SHA-256 do not match.")
    if not artifact.get("chunks"):
        raise ValueError("Processed artifact contains no chunks.")

    return artifact


def main():
    artifact = load_processed_artifact()

    with EVALUATION_PATH.open("r", encoding="utf-8") as evaluation_file:
        cases = json.load(evaluation_file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("The retrieval evaluation dataset is empty or invalid.")

    print("\n========== CIVICTRACK HYBRID RETRIEVAL EVALUATION ==========")
    print(f"Document: {DOCUMENT_ID}")
    print(f"Chunks: {len(artifact['chunks'])}")
    print(f"Evaluation questions: {len(cases)}")
    print(f"Top K: {TOP_K}")
    print(f"Candidate pool per retriever: {CANDIDATE_LIMIT}")
    print("The first reranking run downloads the multilingual cross-encoder.")

    embedder = EmbeddingService()
    reranker = CrossEncoderReranker()
    bm25 = BM25Retriever(
        artifact["chunks"],
        document_metadata=artifact["document"],
    )
    vector_store = QdrantVectorStore()

    metrics_by_method = defaultdict(list)

    try:
        retriever = HybridRetriever(
            chunks=artifact["chunks"],
            embedding_service=embedder,
            vector_store=vector_store,
            bm25_retriever=bm25,
        )

        for case in cases:
            query = case["query"]
            relevant_pages = case["relevant_pages"]

            rankings = retriever.retrieve_candidates(
                query,
                candidate_limit=CANDIDATE_LIMIT,
                document_id=DOCUMENT_ID,
            )
            reranked = reranker.rerank(
                query,
                rankings["hybrid"],
                limit=TOP_K,
            )

            rankings["reranked"] = reranked

            print(f"\n[{case['id']}] {query}")
            print(f"Expected evidence pages: {relevant_pages}")

            for method in ("vector", "bm25", "hybrid", "reranked"):
                results = rankings[method][:TOP_K]
                metrics = calculate_metrics(
                    results,
                    relevant_pages,
                    k=TOP_K,
                )
                metrics_by_method[method].append(metrics)

                if results:
                    top = results[0]
                    score_key = (
                        "reranker_score"
                        if method == "reranked"
                        else "rrf_score"
                        if method == "hybrid"
                        else "bm25_score"
                        if method == "bm25"
                        else "score"
                    )
                    print(
                        f"  {method:8s} top page={top.get('page_numbers')} "
                        f"section={top.get('section')} "
                        f"score={top.get(score_key, 0.0):.4f}"
                    )
                else:
                    print(f"  {method:8s} no results")

    finally:
        vector_store.close()

    print("\n========== MACRO-AVERAGED METRICS ==========")
    print("Metrics use manually labelled relevant page numbers as the pilot gold set.")

    for method in ("vector", "bm25", "hybrid", "reranked"):
        summary = aggregate_metrics(metrics_by_method[method])
        print(f"\n{method.upper()}")
        for metric_name, value in summary.items():
            print(f"  {metric_name}: {value:.4f}")

    print("\n========== EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    main()
