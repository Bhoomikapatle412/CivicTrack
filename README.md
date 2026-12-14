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
- Implemented PDF text extraction, language detection, Unicode normalization, and structure-aware chunking.
- Added an integrated ingestion pipeline and local JSON artifact persistence with SHA-256 source fingerprints.
- Added multilingual E5 embedding generation and persistent local Qdrant vector indexing.
- Added Unicode-aware BM25 keyword retrieval and Reciprocal Rank Fusion (RRF).
- Added multilingual cross-encoder reranking over fused candidates.
- Added an initial bilingual, page-labelled NIDAAN retrieval evaluation set.
- Added bounded evidence-context assembly and response-scoped source/page citation registries.
- Added provider-neutral, Hindi/English grounded answer generation with citation-ID validation and insufficient-evidence handling.
- Added a Google Gemini adapter using the Google Gen AI SDK.
- Added a framework-independent QA service connecting hybrid retrieval to grounded answer generation.
- Added a versioned FastAPI health and question-answer API with validated request/response schemas and in-process endpoint tests.

The current implementation covers ingestion, persistence, hybrid retrieval, grounded answer orchestration, and the initial FastAPI API boundary. The ASGI entry point currently starts without a configured QA service; local runtime composition must still connect the processed document artifact, embedding model, Qdrant index, and Gemini provider before the ask endpoint can answer questions. Frontend development, broader source ingestion, and production faithfulness evaluation remain future stages.

## Proposed Technology Stack

| Component | Technology |
|---|---|
| Frontend | React |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Sentence Transformers, multilingual E5 |
| Reranking | Sentence Transformers CrossEncoder |
| Vector Database | Qdrant |
| Keyword Retrieval | rank-bm25 |
| Fusion | Reciprocal Rank Fusion |
| Document Processing | PyMuPDF |
| Structured Database | PostgreSQL |
| Testing | unittest / pytest |
| Deployment | Docker |

## Knowledge Sources

- [NIDAAN-1100](https://nidaan.cg.gov.in/website/)
- [Bastar District Administration](https://bastar.gov.in/)
- [Jagdalpur Municipal Corporation](https://bastar.gov.in/en/public-utility/nagar-palik-nigam-jagdalpur/)
- [Chhattisgarh CM Helpline](https://cmhelpline.cg.gov.in/)

See [the source registry](docs/data-sources/source-registry.md) for source scope, collection status, and verification requirements. Identified sources must not be treated as verified current information until reviewed. See [the backend API documentation](docs/architecture/backend-api.md) and [grounded answer generation documentation](docs/architecture/grounded-answer-generation.md) for the current backend interfaces.

## Development Roadmap

- [x] Stage 1: Problem definition and planning.
- [x] Stage 2: Repository setup and system architecture.
- [x] Stage 3: Initial source registry, document ingestion, and processed-document storage.
- [x] Stage 4: Multilingual embedding generation and local Qdrant vector indexing.
- [x] Stage 5: BM25 hybrid retrieval, RRF fusion, cross-encoder reranking, and pilot evaluation.
- [ ] Stage 6: Grounded answer orchestration and backend API development.
- [ ] Stage 7: Frontend development.
- [ ] Stage 8: Testing and evaluation.
- [ ] Stage 9: Deployment and final documentation.

## Important Scope Boundary

CivicTrack is an independent civic information assistant, not an official government application. It does not replace existing government grievance systems.

Complaint drafts created by CivicTrack are preparation assistance only. Complaint registration and live complaint tracking will only be supported through authorized integrations.

## Current Project Status

CivicTrack has a local bilingual retrieval foundation combining semantic and keyword search with optional reranking, a grounded answer service, and an injectable FastAPI API boundary. The next priority is local runtime composition so the ASGI application can use the processed NIDAAN artifact, local Qdrant index, embedding model, and configured Gemini provider.

## Vision

Making municipal services easier to understand, access, and navigate through trustworthy AI.
