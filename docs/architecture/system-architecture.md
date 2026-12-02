
# CivicTrack - System Architecture

## 1. Overview

CivicTrack is a bilingual AI-powered civic information and
municipal complaint assistance platform initially designed
for Jagdalpur, Bastar, Chhattisgarh.

The application uses Retrieval-Augmented Generation (RAG)
to provide information grounded in verified government
documents and public-service resources.

## 2. Architectural Goals

- Provide reliable, source-grounded civic information.
- Support Hindi and English queries.
- Separate retrieval from complaint guidance.
- Maintain traceability of information sources.
- Support future authorized government integrations.
- Keep the application modular and scalable.

## 3. System Components

### 3.1 Frontend

Technology: React

Responsibilities:
- Conversational user interface.
- Hindi and English language support.
- Display generated answers.
- Display source citations.
- Complaint preparation interface.
- Feedback collection.

### 3.2 Backend

Technology: Python and FastAPI

Responsibilities:
- API request handling.
- Input validation.
- Query orchestration.
- Authentication and authorization.
- Conversation management.
- Integration with application services.

### 3.3 RAG Engine

Responsibilities:
- Query preprocessing.
- Query rewriting when necessary.
- Embedding generation.
- Semantic retrieval.
- Keyword-based retrieval.
- Hybrid result fusion.
- Reranking.
- Context construction.
- Grounded response generation.

### 3.4 Civic Intelligence Module

Responsibilities:
- Identify relevant civic service categories.
- Recommend appropriate departments.
- Explain complaint procedures.
- Generate complaint descriptions.
- Generate required-information checklists.
- Explain official complaint tracking procedures.

### 3.5 Knowledge Storage

Vector Database: Qdrant

Responsibilities:
- Store document embeddings.
- Maintain document metadata.
- Retrieve semantically relevant passages.

Relational Database: PostgreSQL

Responsibilities:
- User information.
- Conversation records.
- Feedback.
- Document registry.
- Complaint assistance records.

### 3.6 Document Processing Pipeline

Responsibilities:
- Collect verified public documents.
- Extract text from PDFs.
- Clean and normalize extracted content.
- Divide content into chunks.
- Attach metadata and source references.
- Generate embeddings.
- Store processed content in the retrieval index.

## 4. External Government Integration

Initial information sources:

- NIDAAN-1100.
- Bastar District Administration.
- Jagdalpur Municipal Corporation.
- Relevant Chhattisgarh government departments.

CivicTrack will initially provide navigation to existing
government grievance systems.

Direct complaint submission and live complaint tracking
will require an authorized and supported integration.

An integration adapter will be designed to support future
government API access without coupling it to the RAG engine.

## 5. High-Level Data Flow

### Document Ingestion

Official Sources
    -> Document Extraction
    -> Text Cleaning
    -> Chunking
    -> Embedding Generation
    -> Vector and Metadata Indexing

### User Query

Citizen Query
    -> FastAPI
    -> Query Processing
    -> Hybrid Retrieval
    -> Reranking
    -> Context Assembly
    -> LLM Generation
    -> Citation Validation
    -> Response to Citizen

## 6. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React |
| Backend | FastAPI |
| Language | Python |
| LLM | Google Gemini |
| Embeddings | BGE / Sentence Transformers |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Reranker | Cross-Encoder |
| Relational Database | PostgreSQL |
| Document Processing | PyMuPDF |
| Testing | Pytest |
| Deployment | Docker |

## 7. Design Principles

- Modular architecture.
- Separation of concerns.
- Source-grounded generation.
- Privacy by design.
- Secure configuration management.
- Traceable document provenance.
- Graceful handling of missing information.
- Integration through independent service adapters.

## 8. Current Implementation Status

This document describes the proposed architecture.
The components are planned and are not yet implemented.

Architecture decisions will be refined during development.
