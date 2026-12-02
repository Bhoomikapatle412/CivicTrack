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

## Key Features

- Bilingual conversational AI (Hindi and English).
- Retrieval-Augmented Generation (RAG).
- Municipal department identification.
- Complaint registration guidance.
- Complaint preparation assistance.
- Complaint status and escalation guidance.
- Verified source citations.
- Feedback and answer-quality evaluation.

## Proposed Technology Stack

| Component | Technology |
|---|---|
| Frontend | React |
| Backend | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Sentence Transformers / BGE |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| Document Processing | PyMuPDF |
| Database | PostgreSQL |
| Testing | Pytest |
| Deployment | Docker |

## Knowledge Sources

- [NIDAAN-1100](https://nidaan.cg.gov.in/website/)
- [Bastar District Administration](https://bastar.gov.in/)
- [Jagdalpur Municipal Corporation](https://bastar.gov.in/en/public-utility/nagar-palik-nigam-jagdalpur/)
- [Chhattisgarh CM Helpline](https://cmhelpline.cg.gov.in/)

## Development Roadmap

- [ ] Stage 1: Problem definition and planning.
- [ ] Stage 2: Repository setup and system architecture.
- [ ] Stage 3: Data collection and preprocessing.
- [ ] Stage 4: RAG pipeline development.
- [ ] Stage 5: Advanced retrieval and intelligence.
- [ ] Stage 6: Backend development.
- [ ] Stage 7: Frontend development.
- [ ] Stage 8: Testing and evaluation.
- [ ] Stage 9: Deployment and documentation.

## Disclaimer

CivicTrack is an independent civic information assistant, not an official government application. It does not replace existing government grievance systems.

Complaint registration and live tracking will only be supported through authorized integrations.

## Project Status

Currently in initial planning and repository setup.

## Vision

Making municipal services easier to understand, access, and navigate through trustworthy AI.
