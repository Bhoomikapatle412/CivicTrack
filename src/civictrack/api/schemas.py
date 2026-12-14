"""Validated request and response models for the CivicTrack API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Citizen question submitted to the answer endpoint."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about civic services or grievance procedures.",
    )
    response_language: Literal["en", "hi"] | None = Field(
        default=None,
        description="Answer language. When omitted, CivicTrack detects it.",
    )
    retrieval_language: Literal["en", "hi", "mixed", "unknown"] | None = Field(
        default=None,
        description="Optional language filter for indexed evidence passages.",
    )
    document_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="Optional indexed document identifier.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of retrieved passages used for answering.",
    )


class CitationResponse(BaseModel):
    """Source information for one citation included in an answer."""

    citation_id: str
    document_id: str | None = None
    document_title: str
    source_file_name: str | None = None
    source_url: str | None = None
    source_authority: str | None = None
    version: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    section: str
    language: str


class AskResponse(BaseModel):
    """Grounded answer and source metadata returned to the client."""

    query: str
    response_language: Literal["en", "hi"]
    retrieved_count: int = Field(ge=0)
    answer: str
    insufficient_evidence: bool
    citation_ids: list[str] = Field(default_factory=list)
    citations: list[CitationResponse] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Liveness information for the HTTP API process."""

    status: Literal["ok"]
    qa_service_configured: bool
