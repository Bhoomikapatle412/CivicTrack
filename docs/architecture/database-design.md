
# CivicTrack - Database Design

## 1. Overview

CivicTrack uses PostgreSQL for structured application
data and Qdrant for vector-based document retrieval.

The database design separates user interactions,
document management, complaint assistance, and
external integration records.

## 2. Database Technologies

### PostgreSQL

Used for:
- User information.
- Document metadata.
- Conversation history.
- Messages.
- Feedback.
- Complaint preparation records.
- Integration logs.

### Qdrant

Used for:
- Document chunk embeddings.
- Semantic similarity retrieval.
- Metadata-based filtering.
- Vector search.

## 3. Entity Design

### 3.1 Users

Stores registered application users.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| full_name | VARCHAR(150) | User's name |
| email | VARCHAR(255) | Unique email |
| password_hash | TEXT | Hashed password |
| preferred_language | VARCHAR(10) | hi / en |
| created_at | TIMESTAMP | Account creation time |
| updated_at | TIMESTAMP | Last update |

Authentication will be optional for basic civic queries.

### 3.2 Documents

Stores metadata about official government documents.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| title | VARCHAR(255) | Document title |
| source_url | TEXT | Original document URL |
| source_authority | VARCHAR(255) | Publishing authority |
| document_type | VARCHAR(100) | Manual, notice, guideline, etc. |
| language | VARCHAR(10) | Document language |
| publication_date | DATE | Publication date |
| retrieved_at | TIMESTAMP | Collection date |
| version | INTEGER | Document version |
| content_hash | VARCHAR(64) | Content integrity hash |
| status | VARCHAR(30) | Processing status |
| created_at | TIMESTAMP | Record creation time |

### 3.3 Document Chunks

Stores references and metadata for passages
indexed in Qdrant.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| document_id | UUID | Foreign key |
| chunk_index | INTEGER | Chunk sequence |
| page_number | INTEGER | Original page |
| section_heading | TEXT | Section heading |
| chunk_text | TEXT | Extracted passage |
| qdrant_point_id | UUID | Vector database reference |
| created_at | TIMESTAMP | Creation time |

Each chunk belongs to a source document.

The corresponding embedding will be stored in Qdrant,
rather than duplicated in PostgreSQL.

### 3.4 Conversations

Stores user conversation sessions.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| user_id | UUID | Optional user reference |
| session_id | UUID | Anonymous session identifier |
| title | VARCHAR(255) | Conversation title |
| language | VARCHAR(10) | Preferred language |
| created_at | TIMESTAMP | Creation time |
| updated_at | TIMESTAMP | Last activity |

Anonymous sessions will be supported without
requiring account registration.

### 3.5 Messages

Stores individual conversation messages.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| conversation_id | UUID | Foreign key |
| role | VARCHAR(20) | user / assistant |
| content | TEXT | Message content |
| created_at | TIMESTAMP | Creation time |

Retrieved document references and citation metadata
will also be associated with assistant responses.

### 3.6 Feedback

Stores feedback about generated answers.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| message_id | UUID | Assistant message reference |
| rating | INTEGER | User rating |
| feedback_text | TEXT | Optional feedback |
| created_at | TIMESTAMP | Submission time |

### 3.7 Complaint Drafts

Stores complaint preparation assistance.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| conversation_id | UUID | Related conversation |
| service_category | VARCHAR(150) | Suggested service |
| department | VARCHAR(150) | Suggested department |
| complaint_description | TEXT | Generated draft |
| checklist | JSONB | Required information checklist |
| status | VARCHAR(30) | Draft status |
| created_at | TIMESTAMP | Creation time |

Complaint drafts are preparation records, not
officially registered government complaints.

Personal information will be minimized and handled
with appropriate privacy safeguards.

### 3.8 Integration Logs

Records interactions with authorized external services.

| Field | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| integration_name | VARCHAR(100) | External system |
| operation | VARCHAR(100) | Operation performed |
| status | VARCHAR(30) | Success / failure |
| response_code | INTEGER | External response code |
| created_at | TIMESTAMP | Operation time |

Sensitive credentials and personal complaint
information must not be stored in application logs.

## 4. Entity Relationships

- One user can have multiple conversations.
- One conversation can contain multiple messages.
- One conversation can have multiple complaint drafts.
- One assistant message can receive feedback.
- One document can contain multiple chunks.
- Each chunk belongs to one document.

## 5. Vector Database Structure

Qdrant collection:

civictrack_documents

Each vector point will contain:

- Point ID.
- Embedding vector.
- Document ID.
- Chunk ID.
- Document title.
- Source authority.
- Page number.
- Language.
- Publication date.
- Document version.

The embedding model and vector dimensions
will be finalized after model selection.

## 6. Important Database Constraints

- Primary keys will use UUIDs.
- Email addresses must be unique.
- Document chunks must reference valid documents.
- Conversation messages must reference valid conversations.
- Feedback ratings must follow a defined range.
- Document versions must be traceable.
- Foreign-key relationships must be enforced.

## 7. Indexing Strategy

Proposed PostgreSQL indexes:

- Users: email.
- Documents: source_authority, status.
- Document Chunks: document_id.
- Conversations: user_id, session_id.
- Messages: conversation_id, created_at.
- Feedback: message_id.
- Complaint Drafts: conversation_id.

Additional indexes will be introduced based on
query patterns and performance measurements.

## 8. Privacy and Security

- Store password hashes, never plaintext passwords.
- Avoid unnecessary personal data collection.
- Protect sensitive complaint drafts.
- Apply appropriate access controls.
- Do not expose API credentials.
- Define retention and deletion policies.
- Avoid storing sensitive data in logs.

## 9. Implementation Status

This document defines the proposed database design.

The database schema has not yet been implemented.

Final schema decisions will be validated during
backend development.
