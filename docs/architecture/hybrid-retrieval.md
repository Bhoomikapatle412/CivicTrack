# Hybrid Retrieval, Fusion, and Reranking

## Retrieval stages

1. **Dense retrieval:** the multilingual E5 query embedding searches Qdrant.
2. **Lexical retrieval:** BM25Okapi searches tokenized chunk text. Tokenization preserves Unicode letters and numbers, including Devanagari and Latin text.
3. **Fusion:** Reciprocal Rank Fusion combines the independent rankings. It uses rank positions rather than directly comparing BM25 and cosine scores.
4. **Reranking:** an optional multilingual cross-encoder scores the fused candidate passages against the original query and reorders the top results.

## Initial models and dependencies

- Dense embedding: \`intfloat/multilingual-e5-small\` (384 dimensions).
- Reranker: \`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1\`.
- Lexical retrieval: \`rank-bm25\` / BM25Okapi.

The reranker model card reports 15 languages and an Apache-2.0 licence; its MMARCO training data was machine-translated into 14 languages. Hindi retrieval quality must still be validated on CivicTrack's own questions, and should not be assumed from the language count alone.

## Fusion formula

For chunk \(d\), the RRF score is:

\[
\operatorname{RRF}(d)=\sum_{r \in \{vector,bm25\}}\frac{w_r}{k+\operatorname{rank}_r(d)}
\]

The default rank constant is 60 and both retrievers have equal weight. Missing candidates contribute zero for that ranking. The raw vector and BM25 scores are not compared.

## Reranking

The cross-encoder receives the original query and each fused candidate passage as a text pair. It returns a relevance score used only to sort the candidate pool. The original source hash, document ID, page numbers, section, and text remain attached to every result.

Reranking is optional in the retrieval API so tests and constrained environments can run hybrid retrieval without downloading the cross-encoder.

## Pilot evaluation

\`tests/fixtures/nidaan_retrieval_eval.json\` contains initial bilingual queries manually labelled with relevant NIDAAN manual page numbers. These labels form a small pilot set, not a production benchmark.

Run:

\`python -m tests.run_nidaan_hybrid_evaluation\`

The runner compares vector-only, BM25-only, RRF hybrid, and reranked results using macro Precision@5, page-coverage Recall@5, and MRR@5.

The first run downloads the reranker. Scores should be reviewed against the expected evidence pages; high retrieval scores do not by themselves establish answer faithfulness.

## Limitations and next work

- BM25 tokenizes words but does not yet include Hindi morphological normalization or synonym expansion.
- The initial evaluation set is small and hand-labelled.
- The reranker is a baseline and needs validation against domain-specific civic questions.
- Hybrid retrieval does not generate answers and does not submit or track government complaints.

The next stage is grounded response assembly with strict source/page citations, insufficiency handling, and then the FastAPI boundary.
