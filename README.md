# CivicTrack

### AI-Powered Municipal Complaint & Public Service Intelligence Platform

CivicTrack is a bilingual, Retrieval-Augmented Generation (RAG) application designed to help citizens understand municipal services, identify relevant departments, navigate grievance procedures, and access verified public-service information.

**Pilot Location:** Jagdalpur, Bastar, Chhattisgarh, India

**Languages:** Hindi and English

---

## Problem Statement

Citizens often struggle to navigate government websites, public notices, service guidelines, and grievance channels to understand municipal procedures and resolve civic issues.

Although digital grievance platforms provide complaint registration and tracking facilities, citizens may still need assistance identifying the appropriate service category, understanding registration requirements, preparing complaint descriptions, and finding escalation procedures.

CivicTrack aims to bridge this information-access gap through conversational AI and reliable document retrieval.

## Implemented So Far

- Defined the system architecture, RAG workflow, and initial database design.
- Created an official data-source registry with verification requirements.
- Implemented PDF text extraction with page-level metadata and language detection.
- Implemented Hindi/English/mixed-language detection and Unicode text normalization.
- Implemented structure-aware, token-limited document chunking and an integrated ingestion pipeline.
- Added local JSON artifact persistence with SHA-256 source fingerprints and deterministic persisted chunk IDs.
- Added a multilingual embedding service using **intfloat/multilingual-e5-small**.
- Added persistent local Qdrant indexing and vector search with source, page, section, and language payload metadata.
- Added unit tests and a NIDAAN indexing/retrieval smoke-test runner.

The current implementation covers document ingestion, processed-artifact storage, embedding generation, and local vector indexing. Hybrid keyword retrieval, reranking, answer generation, API services, and the user interface remain future implementation stages.

## Proposed Technology Stack

| Component | Technology |
|---|---|
| Frontend | React |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Sentence Transformers, multilingual E5 |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| Document Processing | PyMuPDF |
| Structured Database | PostgreSQL |
| Testing | unittest / pytest |
| Deployment | Docker |

## Knowledge Sources

- [NIDAAN-1100](https://nidaan.cg.gov.in/website/)
- [Bastar District Administration](https://bastar.gov.in/)
- [Jagdalpur Municipal Corporation](https://bastar.gov.in/en/public-utility/nagar-palik-nigam-jagdalpur/)
- [Chhattisgarh CM Helpline](https://cmhelpline.cg.gov.in/)

See [the source registry](docs/data-sources/source-registry.md) for source scope, collection status, and verification requirements. Identified sources must not be treated as verified current information until reviewed.

## Development Roadmap

- [x] Stage 1: Problem definition and planning.
- [x] Stage 2: Repository setup and system architecture.
- [x] Stage 3: Initial source registry, document ingestion, and processed-document storage.
- [x] Stage 4: Multilingual embedding generation and local Qdrant vector indexing.
- [ ] Stage 5: Hybrid retrieval, reranking, and civic intelligence.
- [ ] Stage 6: Backend API development.
- [ ] Stage 7: Frontend development.
- [ ] Stage 8: Testing and evaluation.
- [ ] Stage 9: Deployment and final documentation.

## Important Scope Boundary

CivicTrack is an independent civic information assistant, not an official government application. It does not replace existing government grievance systems.

Complaint drafts created by CivicTrack are preparation assistance only. Complaint registration and live complaint tracking will only be supported through authorized integrations.

## Current Project Status

The project has a working document ingestion and local vector-indexing foundation. The next priority is hybrid retrieval evaluation and grounded response orchestration.

## Vision

Making municipal services easier to understand, access, and navigate through trustworthy AI.
