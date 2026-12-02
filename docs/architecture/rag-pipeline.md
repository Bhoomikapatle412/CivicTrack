
# CivicTrack - RAG Pipeline Architecture

## 1. Overview

CivicTrack uses Retrieval-Augmented Generation (RAG) to
provide citizens with reliable municipal information
grounded in verified government documents.

The RAG pipeline retrieves relevant information from
the knowledge base and supplies it to a Large Language
Model (LLM) to generate context-aware responses.

The system is designed to support Hindi and English
queries.

## 2. Document Ingestion Pipeline

### 2.1 Source Collection

The knowledge base will initially include:

- NIDAAN-1100 citizen documentation.
- Jagdalpur municipal information.
- Bastar district administration documents.
- Chhattisgarh government service guidelines.
- Relevant public notices and citizen charters.

Only verified and relevant sources will be considered.

### 2.2 Document Extraction

Technology: PyMuPDF

Responsibilities:

- Extract text from PDF documents.
- Preserve page references.
- Identify document metadata.
- Handle extraction errors.
- Maintain original source references.

Additional OCR support may be introduced for scanned PDFs.

### 2.3 Text Cleaning

Responsibilities:

- Remove unnecessary whitespace.
- Normalize extracted text.
- Remove repeated headers and footers where appropriate.
- Preserve meaningful headings and section boundaries.
- Handle multilingual content.

### 2.4 Document Chunking

Documents will be divided into smaller meaningful
passages for retrieval.

The initial strategy will investigate:

- Recursive character-based chunking.
- Heading-aware chunking.
- Configurable chunk sizes.
- Overlapping chunks.
- Metadata preservation.

Chunking parameters will be evaluated experimentally.

Each chunk should retain:

- Document ID.
- Document title.
- Source URL.
- Page number.
- Section heading.
- Publication date, when available.
- Language.
- Document version.

## 3. Embedding Generation

Technology: Sentence Transformers / BGE

Responsibilities:

- Convert document chunks into vector representations.
- Generate embeddings for user queries.
- Support semantic similarity retrieval.
- Preserve language compatibility.

The embedding model will be selected after testing
its performance on Hindi and English civic queries.

## 4. Vector Storage

Technology: Qdrant

Responsibilities:

- Store document embeddings.
- Store chunk metadata.
- Perform similarity searches.
- Support metadata filtering.
- Retrieve relevant document passages.

## 5. Query Processing

When a citizen submits a question, the pipeline
will perform:

1. Input validation.
2. Language identification.
3. Query normalization.
4. Intent identification.
5. Query rewriting when required.

The original query will be preserved for reference.

## 6. Hybrid Retrieval

The retrieval system will combine two approaches.

### 6.1 Semantic Retrieval

Technology: Qdrant

Semantic retrieval identifies passages based on
meaning rather than exact keyword matching.

### 6.2 Keyword Retrieval

Technology: BM25

BM25 identifies passages containing relevant
terms and keywords.

It is particularly useful for:

- Government department names.
- Scheme names.
- Complaint categories.
- Official terminology.
- Reference numbers and specific terms.

### 6.3 Result Fusion

Results from semantic and keyword retrieval
will be combined.

The initial implementation will evaluate
Reciprocal Rank Fusion (RRF).

Duplicate passages will be removed.

## 7. Reranking

Technology: Cross-Encoder

Retrieved passages will be evaluated against
the original user query.

The reranking model will assign relevance scores
to candidate passages.

The highest-ranked relevant passages will be
selected for context construction.

## 8. Context Assembly

The selected passages will be assembled into
a structured context for the LLM.

Context should include:

- Retrieved text.
- Document title.
- Source URL.
- Page reference.
- Relevant section.
- Publication or update information.

Only sufficiently relevant and traceable passages
should be included.

## 9. Response Generation

Technology: Google Gemini API

The LLM will receive:

- Original user query.
- Retrieved context.
- Response language.
- Instructions for grounded generation.

Generation requirements:

- Answer using retrieved evidence.
- Do not invent government procedures.
- Distinguish verified facts from suggestions.
- Provide relevant source references.
- Disclose uncertainty when evidence is insufficient.
- Respond in Hindi or English as appropriate.

## 10. Citation and Evidence Validation

The application will validate generated citations
against the retrieved document metadata.

It will check:

- Whether the referenced document exists.
- Whether the cited page or passage was retrieved.
- Whether the answer is supported by the cited context.

Unsupported claims should not be presented as
verified government information.

## 11. Insufficient Context Handling

If relevant evidence cannot be retrieved,
the system should avoid generating a confident answer.

Instead, it should:

- Explain that sufficient information was not found.
- Ask for clarification when appropriate.
- Provide verified official links where available.
- Avoid fabricating contact details or procedures.

## 12. Bilingual Retrieval

The application will support Hindi and English.

The embedding model will be evaluated for
cross-lingual retrieval performance.

The system will preserve the original document
language and generate answers in the user's
preferred language.

## 13. RAG Evaluation

The pipeline will be evaluated using a curated
question-and-answer dataset.

Metrics will include:

- Precision@K.
- Recall@K.
- Mean Reciprocal Rank (MRR).
- Retrieval latency.
- Answer faithfulness.
- Answer relevancy.
- Citation correctness.

Retrieval and generation quality will be evaluated
separately.

## 14. Future Enhancements

- Advanced query decomposition.
- Multilingual query translation.
- Contextual compression.
- Agentic retrieval workflows.
- Knowledge graph integration.
- Automated document update detection.

## 15. Implementation Status

This document defines the proposed RAG architecture.

The pipeline components are planned and have not
yet been implemented.

Implementation decisions will be refined through
testing and evaluation.
